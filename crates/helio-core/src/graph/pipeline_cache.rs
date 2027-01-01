//! Dynamic-rendering pipeline cache keyed by runtime attachment formats.
//!
//! A pass's `wgpu::RenderPipeline` bakes in the color/depth formats of the
//! attachments it will be drawn into. Under the executor's dynamic-rendering
//! model those formats aren't fixed at pass-construction time — the executor
//! can retarget, resize, alias, or reformat a named transient between
//! frames (quality-setting changes, HDR toggles, editor/game-mode target
//! swaps) without the pass re-initializing. Rebuilding a pipeline on every
//! such change is fine; rebuilding it every *frame* is not.
//!
//! [`PipelineFormatCache`] closes that gap: a pass asks for "the pipeline
//! for these formats" every frame, and only pays for a real
//! `Device::create_render_pipeline` on the first frame a given format
//! combination is seen. One cache lives on [`RenderGraph`](super::RenderGraph)
//! and is threaded into every [`PassContext`](crate::PassContext) as
//! `ctx.pipeline_cache`, so passes never need their own per-format map.
//!
//! The cache uses a reader/writer lock because independent passes may record
//! concurrently. Hits take a shared read lock; misses publish under the write
//! lock. Pipelines that must not be built in a frame at all are compiled off
//! it ([`crate::compile`]).
//!
//! What the driver compiled is kept between runs in the device's driver cache
//! file (`PULSAR_PIPELINE_CACHE`), saved when a build ends
//! ([`PipelineFormatCache::save_all`]) and when a graph is dropped. It is written only when
//! it changed, is never larger than [`MAX_CACHE_FILE_BYTES`], and leaves no
//! staging files behind.
//!
//! All graphs of a device share its driver cache, and it stays loaded while one
//! of them lives. A host that makes pipelines before its first graph holds it
//! itself ([`DriverCacheHold`]).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock, Weak};

/// The most a driver cache file may hold. Direct3D 12's cache keeps at most
/// 256 MiB of bytecode; a driver's own data (Vulkan) has no limit of its own.
pub(crate) const MAX_CACHE_FILE_BYTES: usize = 384 << 20;

/// A staging file older than this was left by a save that never ended.
const STALE_STAGING: std::time::Duration = std::time::Duration::from_secs(60 * 60);

/// What is on disk for one device's cache, and the lock of writing it.
#[derive(Default)]
pub(crate) struct Saved {
    /// The bytes of the data last read or written. A cache only changes by
    /// gaining or losing shaders, which changes its length.
    len: Mutex<usize>,
}

/// One device's driver cache, in the process's shared state
/// ([`crate::runtime::Shared`]).
pub(crate) struct DriverCacheRecord {
    cache: Weak<wgpu::PipelineCache>,
    path: Option<PathBuf>,
    saved: Arc<Saved>,
}

/// The file a device of `backend` keeps its driver cache in, where a host
/// names `path`: the API's name goes before the extension. No API can use
/// another's data, so with one file for all a machine that changes its API
/// loses what the other had compiled, every time.
pub fn driver_cache_file(path: &std::path::Path, backend: wgpu::Backend) -> std::path::PathBuf {
    let mut extension = std::ffi::OsString::from(backend.to_str());
    if let Some(own) = path.extension() {
        extension.push(".");
        extension.push(own);
    }
    path.with_extension(extension)
}

// The driver's cache on this machine (std-fs-allowed.txt).
#[allow(clippy::disallowed_methods)]
fn shared_driver_cache(
    device: &wgpu::Device,
    requested_path: Option<std::path::PathBuf>,
) -> (
    Option<Arc<wgpu::PipelineCache>>,
    Option<std::path::PathBuf>,
    Option<Arc<Saved>>,
) {
    if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            log::warn!(
                target: "helio::pipeline",
                "the device lacks PIPELINE_CACHE: every pipeline compiles without a driver cache (device features: {:?})",
                device.features()
            );
        });
        return (None, None, None);
    }
    let requested_path =
        requested_path.map(|path| driver_cache_file(&path, device.adapter_info().backend));

    // All graphs and pass constructors using one Device share this cache.
    // Keep a weak registry entry so closing a renderer releases its Device.
    // The device's identity, not the address of the handle asked with: a
    // handle is cloned freely (a compile worker holds its own), and a key per
    // address made every clone load the cache file again.
    let device_key = {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        device.hash(&mut hasher);
        hasher.finish() as usize
    };
    let mut caches = crate::runtime::shared()
        .driver_caches
        .lock()
        .expect("driver pipeline cache registry poisoned");
    // The registry is process-wide and its key is a raw Device address. Drop
    // dead records so sequential device lifetimes do not accumulate entries.
    caches.retain(|_, record| record.cache.strong_count() > 0);

    if let Some(record) = caches.get(&device_key) {
        if let Some(cache) = record.cache.upgrade() {
            // A graph opts into persistence before adding passes. If an
            // in-memory graph cache exists, replace it with the loaded cache.
            let upgrade_to_persistent = record.path.is_none() && requested_path.is_some();
            if !upgrade_to_persistent {
                return (
                    Some(cache),
                    record.path.clone().or(requested_path),
                    Some(Arc::clone(&record.saved)),
                );
            }
        }
    }

    let path = requested_path;
    let data = path.as_deref().and_then(read_cache_file);
    log::info!(
        target: "helio::pipeline",
        "driver pipeline cache: {} (file {})",
        match &data {
            Some(data) => format!("{} bytes loaded", data.len()),
            None => "starting empty".to_owned(),
        },
        path.as_ref().map_or_else(|| "none: not persisted".to_owned(), |p| p.display().to_string())
    );
    let cache = Arc::new(create_driver_cache(device, data.as_deref()));
    let saved = caches
        .get(&device_key)
        .map(|record| Arc::clone(&record.saved))
        .unwrap_or_default();
    *saved.len.lock().unwrap_or_else(|e| e.into_inner()) = data.as_ref().map_or(0, Vec::len);
    caches.insert(
        device_key,
        DriverCacheRecord {
            cache: Arc::downgrade(&cache),
            path: path.clone(),
            saved: Arc::clone(&saved),
        },
    );
    (Some(cache), path, Some(saved))
}

// The driver's cache on this machine (std-fs-allowed.txt).
#[allow(clippy::disallowed_methods)]
fn read_cache_file(path: &Path) -> Option<Vec<u8>> {
    let len = std::fs::metadata(path).ok()?.len();
    if len > MAX_CACHE_FILE_BYTES as u64 {
        log::info!(
            target: "helio::pipeline",
            "driver pipeline cache: {} is {len} bytes, over the limit; starting empty",
            path.display()
        );
        return None;
    }
    std::fs::read(path).ok()
}

/// Writes `data` to `path` unless it is what is there already. Data over the
/// limit removes the file, so a cache that outgrew it starts again.
// The driver's cache on this machine (std-fs-allowed.txt).
#[allow(clippy::disallowed_methods)]
fn save_cache_file(path: &Path, data: &[u8], saved: &Saved, limit: usize) -> std::io::Result<()> {
    let mut len = saved.len.lock().unwrap_or_else(|e| e.into_inner());
    if data.len() == *len {
        return Ok(());
    }
    if data.len() > limit {
        log::warn!(
            target: "helio::pipeline",
            "driver pipeline cache: {} bytes are over the {limit} byte limit; removing {}",
            data.len(),
            path.display()
        );
        *len = data.len();
        return match std::fs::remove_file(path) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error),
            _ => Ok(()),
        };
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    remove_stale_staging(path);
    // Per-process temp name: several game instances may share one cache file.
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let written = std::fs::write(&tmp, data).and_then(|()| std::fs::rename(&tmp, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    } else {
        *len = data.len();
    }
    log::info!(
        target: "helio::pipeline",
        "driver pipeline cache: saved {} bytes to {} ({})",
        data.len(),
        path.display(),
        if written.is_ok() { "ok" } else { "failed" }
    );
    written
}

/// Removes the staging files of `path` that a killed process left: each is as
/// large as the cache.
// The driver's cache on this machine (std-fs-allowed.txt).
#[allow(clippy::disallowed_methods)]
fn remove_stale_staging(path: &Path) {
    let (Some(parent), Some(stem)) = (path.parent(), path.file_stem()) else {
        return;
    };
    // `name.tmp` and `name.<pid>.tmp`, `name` with or without the API's name.
    let stem = stem.to_string_lossy();
    let base = stem.split('.').next().unwrap_or(&stem);
    let Ok(entries) = std::fs::read_dir(parent) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let stale = name.ends_with(".tmp")
            && name.split('.').next() == Some(base)
            && entry
                .metadata()
                .and_then(|meta| meta.modified())
                .ok()
                .and_then(|time| time.elapsed().ok())
                .is_some_and(|age| age > STALE_STAGING);
        if stale {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// A cache with what an earlier run saved, or an empty one when that was saved
/// by another adapter or backend. wgpu starts empty by itself on data of an
/// older driver, but counts another adapter's data as the caller's mistake, and
/// a machine that changes its card or its graphics API finds just that.
fn create_driver_cache(device: &wgpu::Device, data: Option<&[u8]>) -> wgpu::PipelineCache {
    // SAFETY: `data` is what `persist` wrote from `PipelineCache::get_data`,
    // and wgpu checks whose it is.
    let create = |data| unsafe {
        device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
            label: Some("Helio Pipeline Cache"),
            data,
            fallback: true,
        })
    };
    let Some(data) = data else {
        return create(None);
    };
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let cache = create(Some(data));
    match pollster::block_on(scope.pop()) {
        None => cache,
        Some(why) => {
            log::info!(
                target: "helio::pipeline",
                "driver pipeline cache: the saved one is not this device's, starting empty ({why})"
            );
            create(None)
        }
    }
}

/// The wgpu cache shared by all pipeline construction for this device.
pub(crate) fn driver_cache_for_device(device: &wgpu::Device) -> Option<Arc<wgpu::PipelineCache>> {
    let path = std::env::var_os("PULSAR_PIPELINE_CACHE").map(std::path::PathBuf::from);
    shared_driver_cache(device, path).0
}

/// Keeps a device's driver cache loaded. A graph does while it lives; a host
/// that makes pipelines before its first graph (a renderer's scene derivations)
/// holds one meanwhile. With neither, the registry's weak entry dies after each
/// pipeline: the next reads the whole file again, and what was compiled is lost.
#[must_use = "the cache is let go when this is dropped"]
pub struct DriverCacheHold {
    _cache: Option<Arc<wgpu::PipelineCache>>,
}

impl DriverCacheHold {
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            _cache: driver_cache_for_device(device),
        }
    }
}

#[cfg(test)]
mod binding_tests {
    use super::PipelineFormatCache;

    fn assert_sync<T: Sync>() {}

    #[test]
    fn pipeline_cache_is_safe_to_share_with_recording_workers() {
        assert_sync::<PipelineFormatCache>();
    }
}

#[cfg(test)]
mod cache_file_tests {
    #![allow(clippy::disallowed_methods)]
    use super::{save_cache_file, Saved, STALE_STAGING};

    #[test]
    fn a_save_writes_only_what_changed_and_stays_under_the_limit() {
        let dir = std::env::temp_dir().join(format!("helio-cache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("pipeline_cache.dx12.bin");
        let saved = Saved::default();

        save_cache_file(&path, &[1; 10], &saved, 100).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), [1; 10]);
        // The same length is the same cache: nothing is written.
        save_cache_file(&path, &[2; 10], &saved, 100).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), [1; 10]);

        // A staging file a killed process left goes at the next save; a
        // recent one is another process's save in progress.
        let old = dir.join("pipeline_cache.dx12.1.tmp");
        let recent = dir.join("pipeline_cache.dx12.2.tmp");
        std::fs::write(&old, [0]).unwrap();
        std::fs::write(&recent, [0]).unwrap();
        let file = std::fs::File::options().write(true).open(&old).unwrap();
        file.set_modified(std::time::SystemTime::now() - 2 * STALE_STAGING)
            .unwrap();
        drop(file);
        save_cache_file(&path, &[3; 20], &saved, 100).unwrap();
        assert!(!old.exists() && recent.exists());
        assert_eq!(std::fs::read(&path).unwrap(), [3; 20]);

        // Past the limit the file is removed rather than grown.
        save_cache_file(&path, &[4; 101], &saved, 100).unwrap();
        assert!(!path.exists());
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[cfg(test)]
mod driver_cache_tests {
    use super::{create_driver_cache, driver_cache_file, driver_cache_for_device, DriverCacheHold};
    use std::path::Path;
    use std::sync::Arc;

    #[test]
    fn each_graphics_api_has_a_cache_file_of_its_own() {
        let named = Path::new("cache/pipeline_cache.bin");
        let of = |backend| driver_cache_file(named, backend);
        assert_eq!(
            of(wgpu::Backend::Dx12),
            Path::new("cache/pipeline_cache.dx12.bin")
        );
        assert_eq!(
            of(wgpu::Backend::Vulkan),
            Path::new("cache/pipeline_cache.vulkan.bin")
        );
        assert_eq!(
            driver_cache_file(Path::new("cache/pipelines"), wgpu::Backend::Vulkan),
            Path::new("cache/pipelines.vulkan")
        );
    }

    fn device() -> Option<wgpu::Device> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        let required_features = wgpu::Features::PIPELINE_CACHE;
        if !adapter.features().contains(required_features) {
            return None;
        }
        let descriptor = wgpu::DeviceDescriptor {
            required_features,
            ..Default::default()
        };
        Some(
            pollster::block_on(adapter.request_device(&descriptor))
                .ok()?
                .0,
        )
    }

    fn compile(device: &wgpu::Device, cache: &wgpu::PipelineCache) {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl("@compute @workgroup_size(1) fn main() {}".into()),
        });
        let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: Some(cache),
        });
    }

    /// Pipelines made one by one before any graph share one cache while a host
    /// holds it, so its file is read once.
    #[test]
    fn a_held_cache_is_the_one_every_pipeline_gets() {
        let Some(device) = device() else {
            eprintln!("skipped: no adapter with PIPELINE_CACHE");
            return;
        };
        let let_go = Arc::downgrade(&driver_cache_for_device(&device).expect("a cache"));
        assert!(let_go.upgrade().is_none(), "nobody holds it");

        let hold = DriverCacheHold::new(&device);
        let first = Arc::downgrade(&driver_cache_for_device(&device).expect("a cache"));
        let second = driver_cache_for_device(&device).expect("a cache");
        assert!(first
            .upgrade()
            .is_some_and(|first| Arc::ptr_eq(&first, &second)));
        drop((hold, second));
        assert!(first.upgrade().is_none(), "the hold ends with its owner");
    }

    /// The cache file outlives a change of card, graphics API or engine
    /// release, and may be damaged. None of that may raise an error, and
    /// pipelines must still build with the cache.
    #[test]
    fn a_cache_saved_by_another_backend_is_started_empty() {
        let Some(device) = device() else {
            eprintln!("skipped: no adapter with PIPELINE_CACHE");
            return;
        };
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let saved = create_driver_cache(&device, None);
        compile(&device, &saved);
        let own = saved.get_data().expect("the device has a pipeline cache");
        // wgpu's header: 8 bytes of magic, its version, the pointer size, then
        // the backend.
        let mut foreign = own.clone();
        foreign[16] ^= 0xff;

        // What another engine release's wgpu would have written (its header
        // version), and a file cut short, overwritten or emptied.
        let mut other_release = own.clone();
        other_release[8] ^= 0xff;
        let cut_in_the_header = own[..10.min(own.len())].to_vec();
        let cut_in_the_data = own[..own.len() / 2].to_vec();
        let garbage = (0..4096u32).map(|n| (n * 31 % 251) as u8).collect();

        for data in [
            own,
            foreign,
            other_release,
            cut_in_the_header,
            cut_in_the_data,
            garbage,
            Vec::new(),
        ] {
            let cache = create_driver_cache(&device, Some(&data));
            compile(&device, &cache);
            assert!(cache.get_data().is_some());
        }
        assert!(pollster::block_on(scope.pop()).is_none());
    }
}

/// Identifies one pipeline variant: which pass owns it, which attachment
/// formats it must match, and an opaque discriminator for passes that keep
/// more than one pipeline per format set (e.g. opaque vs. alpha-blend, or a
/// MSAA sample count).
///
/// Built via [`attachment_format`](super::attachment_format) against the
/// slots a pass actually binds, so a stale key can never alias two
/// genuinely different attachment layouts onto the same cache entry.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PipelineFormatKey {
    /// The owning pass's `RenderPass::name()`. Names are unique and
    /// `'static` per the trait contract, so this alone partitions the cache
    /// per pass without needing a `TypeId`.
    pub pass: &'static str,
    /// One entry per color attachment, in attachment order.
    pub color_formats: Vec<wgpu::TextureFormat>,
    /// Depth/stencil attachment format, if the pipeline has one.
    pub depth_format: Option<wgpu::TextureFormat>,
    /// Pass-defined discriminator distinguishing multiple pipelines that
    /// would otherwise share the same formats (default 0).
    pub variant: u64,
}

impl PipelineFormatKey {
    pub fn new(
        pass: &'static str,
        color_formats: impl Into<Vec<wgpu::TextureFormat>>,
        depth_format: Option<wgpu::TextureFormat>,
    ) -> Self {
        Self {
            pass,
            color_formats: color_formats.into(),
            depth_format,
            variant: 0,
        }
    }

    /// Distinguishes a second pipeline for the same pass and formats (e.g.
    /// an alpha-blend variant of an otherwise-identical opaque pipeline).
    pub fn with_variant(mut self, variant: u64) -> Self {
        self.variant = variant;
        self
    }
}

/// Executor-owned cache mapping [`PipelineFormatKey`] to a built pipeline.
#[derive(Default)]
pub struct PipelineFormatCache {
    entries: Arc<RwLock<HashMap<PipelineFormatKey, Arc<wgpu::RenderPipeline>>>>,
    /// Serializes only cache-miss construction. Hits never take this lock;
    /// the second lookup after acquiring it guarantees one build per key even
    /// when independent recording workers request the same variant together.
    build_lock: Arc<Mutex<()>>,
    driver_cache: Option<Arc<wgpu::PipelineCache>>,
    persistent_path: Option<std::path::PathBuf>,
    saved: Option<Arc<Saved>>,
}

const MAX_PIPELINE_VARIANTS: usize = 512;

fn trim_pipeline_entries(
    entries: &mut HashMap<PipelineFormatKey, Arc<wgpu::RenderPipeline>>,
    preserve: &PipelineFormatKey,
) {
    while entries.len() > MAX_PIPELINE_VARIANTS {
        let Some(old_key) = entries.keys().find(|key| *key != preserve).cloned() else {
            break;
        };
        entries.remove(&old_key);
    }
}

impl PipelineFormatCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a cache backed by wgpu's driver-validated pipeline cache when
    /// the adapter exposes the feature. Invalid or foreign blobs are safely
    /// ignored by wgpu's fallback mode.
    pub fn with_persistent_path(
        device: &wgpu::Device,
        path: impl Into<std::path::PathBuf>,
    ) -> Self {
        let path = path.into();
        let (driver_cache, persistent_path, saved) = shared_driver_cache(device, Some(path));
        Self {
            entries: Arc::new(RwLock::new(HashMap::new())),
            build_lock: Arc::new(Mutex::new(())),
            driver_cache,
            persistent_path,
            saved,
        }
    }

    /// Creates a driver-backed in-memory cache without persistence.
    pub fn with_device(device: &wgpu::Device) -> Self {
        let path = std::env::var_os("PULSAR_PIPELINE_CACHE").map(std::path::PathBuf::from);
        let (driver_cache, persistent_path, saved) = shared_driver_cache(device, path);
        let mut cache = Self::default();
        cache.driver_cache = driver_cache;
        cache.persistent_path = persistent_path;
        cache.saved = saved;
        cache
    }

    /// Returns the cached pipeline for `key`, building it with `build` on a
    /// miss. `build` runs at most once per distinct key — subsequent frames
    /// whose resolved attachment formats hash to the same key reuse the same
    /// `Arc<wgpu::RenderPipeline>` at the cost of one hash-map lookup.
    ///
    /// Pass this the exact key you already used to look the format up via
    /// [`attachment_format`](super::attachment_format), so a mismatch
    /// between "what the executor resolved" and "what the pipeline was
    /// built for" can't happen.
    pub fn get_or_create(
        &self,
        key: PipelineFormatKey,
        build: impl FnOnce() -> wgpu::RenderPipeline,
    ) -> Arc<wgpu::RenderPipeline> {
        if let Some(existing) = self
            .entries
            .read()
            .expect("pipeline cache poisoned")
            .get(&key)
        {
            return existing.clone();
        }
        let _build_guard = self
            .build_lock
            .lock()
            .expect("pipeline build lock poisoned");
        if let Some(existing) = self
            .entries
            .read()
            .expect("pipeline cache poisoned")
            .get(&key)
        {
            return existing.clone();
        }
        let pipeline = Arc::new(build());
        let mut entries = self.entries.write().expect("pipeline cache poisoned");
        let result = entries
            .entry(key.clone())
            .or_insert_with(|| pipeline.clone())
            .clone();
        trim_pipeline_entries(&mut entries, &key);
        result
    }

    /// Drops every cached pipeline. The executor does *not* call this on
    /// resize (resizing changes extents, not formats) — only call it
    /// yourself after a shader/layout hot-reload invalidates pipelines out
    /// from under their format keys.
    pub fn clear(&self) {
        self.entries
            .write()
            .expect("pipeline cache poisoned")
            .clear();
    }

    /// Drops every cached pipeline owned by the pass named `name`, so the next
    /// request builds from the pass's current recipe. Other passes' entries
    /// are untouched. Returns how many cached pipelines were removed.
    ///
    /// For a pass swapped in place (shader hot reload): its pipelines are keyed
    /// by pass name, so without this the new instance would be handed the old
    /// instance's pipelines.
    pub fn invalidate_pass(&self, name: &'static str) -> usize {
        let mut entries = self.entries.write().expect("pipeline cache poisoned");
        let before = entries.len();
        entries.retain(|key, _| key.pass != name);
        before - entries.len()
    }

    /// Number of distinct pipeline variants currently cached (debug/profiling).
    pub fn len(&self) -> usize {
        self.entries.read().expect("pipeline cache poisoned").len()
    }

    pub fn has_driver_cache(&self) -> bool {
        self.driver_cache.is_some()
    }

    /// Saves every live device's driver cache that changed, on the host's compute
    /// pool: a build that just ended does not wait for the disk, and a process
    /// that is killed later keeps what it compiled.
    pub(crate) fn save_all() {
        let live: Vec<_> = crate::runtime::shared()
            .driver_caches
            .lock()
            .expect("driver pipeline cache registry poisoned")
            .values()
            .filter_map(|record| {
                Some((
                    record.cache.upgrade()?,
                    record.path.clone()?,
                    Arc::clone(&record.saved),
                ))
            })
            .collect();
        if live.is_empty() {
            return;
        }
        helio_tasks::compute(move || {
            for (cache, path, saved) in &live {
                if let Some(data) = cache.get_data() {
                    let _ = save_cache_file(path, &data, saved, MAX_CACHE_FILE_BYTES);
                }
            }
        });
    }

    /// Persists the opaque driver blob atomically, when it changed. The blob is
    /// only useful on the same compatible adapter; wgpu performs that
    /// validation on load.
    pub fn persist(&self) -> std::io::Result<()> {
        let (Some(path), Some(saved)) = (&self.persistent_path, &self.saved) else {
            log::debug!(target: "helio::pipeline", "driver pipeline cache: not saved (no file configured)");
            return Ok(());
        };
        let Some(data) = self
            .driver_cache
            .as_ref()
            .and_then(|cache| cache.get_data())
        else {
            log::debug!(target: "helio::pipeline", "driver pipeline cache: not saved (the device has no cache or the backend gave no data)");
            return Ok(());
        };
        save_cache_file(path, &data, saved, MAX_CACHE_FILE_BYTES)
    }
}

impl Drop for PipelineFormatCache {
    fn drop(&mut self) {
        let _ = self.persist();
    }
}
