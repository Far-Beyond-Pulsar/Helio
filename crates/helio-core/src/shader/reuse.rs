//! What a pipeline was built from, so building it again for an edited shader
//! compiles that shader and takes the rest as it is.
//!
//! A pass can only be built by its constructor, so a shader edit builds the
//! whole graph again; without this it also compiled every shader of it again,
//! hundreds of pipelines for one changed line. [`recorded`] keeps the modules
//! and pipelines a build makes ([`BuiltPipelines`], owned by the graph). The
//! build for an edit is given the ones of the graph it replaces: a module
//! with the same text is the module there is, and a pipeline of such modules
//! with the same state is the pipeline there is.
//!
//! A pipeline layout cannot be compared, so a pipeline is only taken from the
//! crates whose shaders the edit does not change: within a crate one shader's
//! bindings may shape the layout another is built with. Pipelines with the
//! same label, modules and state are told apart by their order, which is the
//! same in both builds: the same code runs with the same configuration.
//!
//! This is hot reload's alone. A build for any other reason compiles as it
//! always did, and where there is no source tree nothing is kept.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::hash::{Hash, Hasher};
use std::panic::Location;
use std::sync::{Arc, Mutex};

use super::{Deferred, DeferredCompute, DeferredRender};

/// The modules and pipelines one build made or took over.
#[derive(Default)]
pub struct BuiltPipelines {
    count: Reused,
    kept: Mutex<Kept>,
}

#[derive(Default)]
struct Kept {
    /// By label and text.
    modules: HashMap<(String, u64), wgpu::ShaderModule>,
    compute: HashMap<String, Vec<DeferredCompute>>,
    render: HashMap<String, Vec<DeferredRender>>,
}

/// How many of a build's pipelines were taken over, and how many it compiled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reused {
    pub reused: usize,
    pub compiled: usize,
}

struct Scope {
    from: Option<Arc<BuiltPipelines>>,
    /// Crates whose shaders changed: nothing of theirs is taken over.
    changed: Vec<String>,
    kept: Kept,
    /// Modules taken over: only their pipelines are.
    taken: HashSet<wgpu::ShaderModule>,
    count: Reused,
}

thread_local! {
    static SCOPE: RefCell<Option<Scope>> = const { RefCell::new(None) };
}

/// Runs `build` on this thread keeping what it makes, and taking from `from`
/// what the edited shaders of the `changed` crates leave as it is. Without a
/// source tree on this machine it only runs `build`.
pub fn recorded<R>(
    from: Option<Arc<BuiltPipelines>>,
    changed: Vec<String>,
    build: impl FnOnce() -> R,
) -> (R, Option<Arc<BuiltPipelines>>) {
    if !super::hot::has_sources() {
        return (build(), None);
    }
    /// Puts the scope around this one back, also when `build` panics.
    struct Restore(Option<Scope>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SCOPE.with(|scope| *scope.borrow_mut() = self.0.take());
        }
    }
    let restore = Restore(SCOPE.with(|scope| {
        scope.borrow_mut().replace(Scope {
            from,
            changed,
            kept: Kept::default(),
            taken: HashSet::new(),
            count: Reused::default(),
        })
    }));
    let result = build();
    let scope = SCOPE.with(|scope| scope.borrow_mut().take());
    drop(restore);
    let (kept, count) = scope.map(|scope| (scope.kept, scope.count)).unzip();
    let built = BuiltPipelines {
        count: count.unwrap_or_default(),
        kept: Mutex::new(kept.unwrap_or_default()),
    };
    (result, Some(Arc::new(built)))
}

/// The module of `text`: the one there is, or the one `create` makes.
pub(super) fn module(
    label: &str,
    text: &str,
    caller: &'static Location<'static>,
    create: impl FnOnce() -> wgpu::ShaderModule,
) -> wgpu::ShaderModule {
    if SCOPE.with(|scope| scope.borrow().is_none()) {
        return create();
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    text.hash(&mut hasher);
    let key = (label.to_owned(), hasher.finish());
    let known = SCOPE.with(|scope| {
        let mut scope = scope.borrow_mut();
        let scope = scope.as_mut()?;
        if let Some(module) = scope.kept.modules.get(&key) {
            return Some(module.clone());
        }
        let from = scope.from.as_ref()?;
        let module = from.lock().modules.get(&key)?.clone();
        let owner = super::hot::crate_of(caller)?;
        if scope.changed.contains(&owner) {
            return None;
        }
        scope.taken.insert(module.clone());
        scope.kept.modules.insert(key.clone(), module.clone());
        Some(module)
    });
    known.unwrap_or_else(|| {
        let module = create();
        SCOPE.with(|scope| {
            if let Some(scope) = scope.borrow_mut().as_mut() {
                scope.kept.modules.insert(key, module.clone());
            }
        });
        module
    })
}

/// The pipeline of `descriptor`: the one there is, or the one `create` makes.
pub(super) fn compute(
    descriptor: wgpu::ComputePipelineDescriptor<'_>,
    create: impl FnOnce(wgpu::ComputePipelineDescriptor<'_>) -> DeferredCompute,
) -> DeferredCompute {
    if SCOPE.with(|scope| scope.borrow().is_none()) {
        return create(descriptor);
    }
    let mut key = String::new();
    let _ = write!(
        key,
        "{:?} {} ",
        descriptor.label,
        descriptor.layout.is_some()
    );
    write_stage(
        &mut key,
        descriptor.module,
        descriptor.entry_point,
        &descriptor.compilation_options,
    );
    let modules = [Some(descriptor.module.clone()), None];
    take_or(
        key,
        modules,
        |kept| &mut kept.compute,
        || create(descriptor),
    )
}

/// The pipeline of `descriptor`: the one there is, or the one `create` makes.
pub(super) fn render(
    descriptor: wgpu::RenderPipelineDescriptor<'_>,
    create: impl FnOnce(wgpu::RenderPipelineDescriptor<'_>) -> DeferredRender,
) -> DeferredRender {
    if SCOPE.with(|scope| scope.borrow().is_none()) {
        return create(descriptor);
    }
    let mut key = String::new();
    let _ = write!(
        key,
        "{:?} {} {:?} {:?} {:?} {:?} {:?} ",
        descriptor.label,
        descriptor.layout.is_some(),
        descriptor.primitive,
        descriptor.depth_stencil,
        descriptor.multisample,
        descriptor.multiview_mask,
        descriptor.vertex.buffers,
    );
    write_stage(
        &mut key,
        descriptor.vertex.module,
        descriptor.vertex.entry_point,
        &descriptor.vertex.compilation_options,
    );
    let fragment = descriptor.fragment.as_ref();
    if let Some(fragment) = fragment {
        let _ = write!(key, "{:?} ", fragment.targets);
        write_stage(
            &mut key,
            fragment.module,
            fragment.entry_point,
            &fragment.compilation_options,
        );
    }
    let modules = [
        Some(descriptor.vertex.module.clone()),
        fragment.map(|fragment| fragment.module.clone()),
    ];
    take_or(key, modules, |kept| &mut kept.render, || create(descriptor))
}

fn write_stage(
    key: &mut String,
    module: &wgpu::ShaderModule,
    entry_point: Option<&str>,
    options: &wgpu::PipelineCompilationOptions<'_>,
) {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    module.hash(&mut hasher);
    let _ = write!(
        key,
        "{:x} {entry_point:?} {:?} {} ",
        hasher.finish(),
        options.constants,
        options.zero_initialize_workgroup_memory
    );
}

fn take_or<T: Send + Sync>(
    key: String,
    modules: [Option<wgpu::ShaderModule>; 2],
    of: impl Fn(&mut Kept) -> &mut HashMap<String, Vec<Deferred<T>>>,
    create: impl FnOnce() -> Deferred<T>,
) -> Deferred<T> {
    let known = SCOPE.with(|scope| {
        let mut scope = scope.borrow_mut();
        let scope = scope.as_mut()?;
        let order = of(&mut scope.kept).get(&key).map_or(0, Vec::len);
        let from = scope.from.as_ref()?;
        if modules
            .iter()
            .flatten()
            .any(|module| !scope.taken.contains(module))
        {
            return None;
        }
        let pipeline = of(&mut from.lock()).get(&key)?.get(order)?.clone();
        pipeline.is_built().then_some(pipeline)
    });
    let reused = known.is_some();
    let pipeline = known.unwrap_or_else(create);
    SCOPE.with(|scope| {
        if let Some(scope) = scope.borrow_mut().as_mut() {
            scope.count.reused += usize::from(reused);
            scope.count.compiled += usize::from(!reused);
            of(&mut scope.kept)
                .entry(key)
                .or_default()
                .push(pipeline.clone());
        }
    });
    pipeline
}

impl BuiltPipelines {
    /// What the build took over and what it compiled.
    pub fn count(&self) -> Reused {
        self.count
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Kept> {
        self.kept.lock().unwrap_or_else(|e| e.into_inner())
    }
}
