//! A graph's schedule as data: what each pass reads and writes, which passes it
//! waits for, how long it took, and how long each texture the graph allocates
//! is live. What a capture view draws. Nothing is gathered until it is asked
//! for.

use std::fmt;
use std::sync::Arc;

use super::execution::RenderGraph;
use super::ports::Direction;
use super::resource_lifetime::pass_uses;

/// One pass of the frame's schedule.
#[derive(Clone, Debug, PartialEq)]
pub struct CapturedPass {
    pub name: &'static str,
    /// The graph file's node that added it.
    pub node: Option<Arc<str>>,
    /// The columns it reads and those it writes. One read as the previous
    /// frame left it says so, and makes the pass wait for nothing.
    pub reads: Vec<String>,
    pub writes: Vec<String>,
    /// The earlier passes (by index) that last wrote something it reads.
    pub after: Vec<usize>,
    /// The last measured times, where the profiler has them.
    pub cpu_ms: Option<f32>,
    pub gpu_ms: Option<f32>,
}

/// One texture the graph allocates.
#[derive(Clone, Debug, PartialEq)]
pub struct CapturedResource {
    pub name: String,
    /// The first pass that writes it and the last that uses it, by index.
    pub first_pass: usize,
    pub last_pass: usize,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub mips: u32,
    pub format: wgpu::TextureFormat,
    /// Kept for the next frame, so its memory is shared with nothing.
    pub kept: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct GraphCapture {
    /// In execution order.
    pub passes: Vec<CapturedPass>,
    /// In the order they are first written.
    pub resources: Vec<CapturedResource>,
}

impl RenderGraph {
    /// The current schedule. Empty before the graph has its first size.
    pub fn capture(&self) -> GraphCapture {
        let (timings, ..) = self.profiler().export_timings();
        let mut last_writer = std::collections::HashMap::new();
        let passes = self
            .passes
            .iter()
            .zip(&self.port_maps)
            .enumerate()
            .map(|(index, (pass, map))| {
                let mut reads = Vec::new();
                let mut writes = Vec::new();
                let mut written = Vec::new();
                let mut after = Vec::new();
                for (column, decl, previous) in pass_uses(&map.decls, &map.bound, &map.lists) {
                    let name = &self.table.columns[column].name;
                    if previous {
                        reads.push(format!("{name} (last frame)"));
                    } else if decl.direction != Direction::Output {
                        reads.push(name.clone());
                        after.extend(last_writer.get(&column).copied());
                    }
                    if decl.direction != Direction::Input {
                        writes.push(name.clone());
                        written.push(column);
                    }
                }
                reads.dedup();
                writes.dedup();
                last_writer.extend(written.into_iter().map(|column| (column, index)));
                after.sort_unstable();
                after.dedup();
                let node = self
                    .member_slots
                    .get(index)
                    .and_then(|&slot| self.origins.get(slot).cloned().flatten());
                let timing = timings.iter().find(|timing| timing.name == pass.name());
                CapturedPass {
                    name: pass.name(),
                    node,
                    reads,
                    writes,
                    after,
                    cpu_ms: timing.map(|timing| timing.cpu_ms),
                    gpu_ms: timing.map(|timing| timing.gpu_ms).filter(|&ms| ms > 0.0),
                }
            })
            .collect();
        let mut resources: Vec<_> = self
            .resources
            .values()
            .map(|lifetime| CapturedResource {
                name: lifetime.name.clone(),
                first_pass: lifetime.first_write_pass,
                last_pass: lifetime.last_read_pass,
                width: lifetime.width,
                height: lifetime.height,
                layers: lifetime.depth_or_array_layers,
                mips: lifetime.mip_level_count,
                format: lifetime.format,
                kept: lifetime.retained,
            })
            .collect();
        resources.sort_by(|a, b| (a.first_pass, &a.name).cmp(&(b.first_pass, &b.name)));
        GraphCapture { passes, resources }
    }
}

/// A report a person can read and keep.
impl fmt::Display for GraphCapture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Passes, in execution order:")?;
        for (index, pass) in self.passes.iter().enumerate() {
            let time = |ms: Option<f32>| ms.map_or("-".to_owned(), |ms| format!("{ms:.3} ms"));
            writeln!(
                f,
                "{index:3} {} (cpu {}, gpu {})",
                pass.name,
                time(pass.cpu_ms),
                time(pass.gpu_ms)
            )?;
            writeln!(f, "      reads {}", pass.reads.join(", "))?;
            writeln!(f, "      writes {}", pass.writes.join(", "))?;
            writeln!(f, "      after {:?}", pass.after)?;
        }
        writeln!(
            f,
            "Textures the graph allocates, and the passes they live over:"
        )?;
        for r in &self.resources {
            writeln!(
                f,
                "  {} {}x{}x{} {} mips {:?}: {}..{}{}",
                r.name,
                r.width,
                r.height,
                r.layers,
                r.mips,
                r.format,
                r.first_pass,
                r.last_pass,
                if r.kept {
                    ", kept for the next frame"
                } else {
                    ""
                }
            )?;
        }
        Ok(())
    }
}
