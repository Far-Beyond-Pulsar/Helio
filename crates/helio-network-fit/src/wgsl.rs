//! The generated file: how a network is written as WGSL, and read back.

use std::fmt::Write;

use crate::{Layer, Network, Output, LEAK, SOFTPLUS_MOST};

/// Starts the line the file's reader takes the network's shape from.
const SHAPE: &str = "// network: ";

fn output_name(output: Output) -> &'static str {
    match output {
        Output::Linear => "linear",
        Output::Square => "square",
        Output::Softplus => "softplus",
    }
}

/// `v`, exactly.
fn number(v: f32) -> String {
    assert!(v.is_finite(), "a network's numbers are finite");
    format!("{v:?}")
}

fn list(values: impl IntoIterator<Item = f32>) -> String {
    values
        .into_iter()
        .map(number)
        .collect::<Vec<_>>()
        .join(", ")
}

pub(crate) fn write(net: &Network, name: &str, about: &str, regenerate: &str) -> String {
    assert!(net.outputs() <= 4, "a network gives a vec4 at most");
    let mut out = String::new();
    for line in about.lines() {
        writeln!(out, "// {line}").unwrap();
    }
    writeln!(out, "//\n// Generated: do not edit. {regenerate}").unwrap();
    let sizes: Vec<String> = std::iter::once(net.inputs())
        .chain(net.layers.iter().map(|layer| layer.rows))
        .map(|size| size.to_string())
        .collect();
    writeln!(
        out,
        "{SHAPE}{} {}\nfn {name}(x: array<vec4<f32>, {}>) -> vec4<f32> {{",
        sizes.join("-"),
        output_name(net.output),
        net.inputs().div_ceil(4)
    )
    .unwrap();
    for (k, layer) in net.layers.iter().enumerate() {
        let last = k + 1 == net.layers.len();
        for row in 0..layer.rows.div_ceil(4) {
            let at = |r: usize, c: usize| {
                if row * 4 + r < layer.rows && c < layer.columns {
                    layer.weights[(row * 4 + r) * layer.columns + c]
                } else {
                    0.0
                }
            };
            let bias = (0..4).map(|r| layer.biases.get(row * 4 + r).copied().unwrap_or(0.0));
            let mut sum = format!("vec4<f32>({})", list(bias));
            for block in 0..layer.columns.div_ceil(4) {
                let columns: Vec<f32> = (0..4)
                    .flat_map(|c| (0..4).map(move |r| (r, block * 4 + c)))
                    .map(|(r, c)| at(r, c))
                    .collect();
                let from = if k == 0 {
                    format!("x[{block}]")
                } else {
                    format!("h{}_{block}", k - 1)
                };
                write!(sum, "\n        + mat4x4<f32>({}) * {from}", list(columns)).unwrap();
            }
            if last {
                writeln!(out, "    let y = {sum};").unwrap();
            } else {
                writeln!(out, "    let s{k}_{row} = {sum};").unwrap();
                writeln!(
                    out,
                    "    let h{k}_{row} = max(s{k}_{row}, {LEAK:?} * s{k}_{row});"
                )
                .unwrap();
            }
        }
    }
    // The lanes past the outputs are 0, whatever the output goes through.
    let lanes: Vec<&str> = (0..4)
        .map(|lane| if lane < net.outputs() { "1.0" } else { "0.0" })
        .collect();
    let y = match net.output {
        Output::Linear => "y".to_owned(),
        Output::Square => "max(y, vec4<f32>(0.0)) * max(y, vec4<f32>(0.0))".to_owned(),
        Output::Softplus => format!(
            "min(max(y, vec4<f32>(0.0)) + log(1.0 + exp(-min(abs(y), vec4<f32>(60.0)))), vec4<f32>({SOFTPLUS_MOST:?}))"
        ),
    };
    writeln!(
        out,
        "    return ({y}) * vec4<f32>({});\n}}",
        lanes.join(", ")
    )
    .unwrap();
    out
}

pub(crate) fn read(wgsl: &str) -> Result<Network, String> {
    let shape = wgsl
        .lines()
        .find_map(|line| line.strip_prefix(SHAPE))
        .ok_or("no network in the file")?;
    let (sizes, output) = shape
        .trim()
        .split_once(' ')
        .ok_or("no output in the shape")?;
    let sizes = sizes
        .split('-')
        .map(|size| size.parse::<usize>().map_err(|e| format!("{size}: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    if sizes.len() < 2 || sizes.contains(&0) {
        return Err(format!("{shape}: not a network's shape"));
    }
    let output = [Output::Linear, Output::Square, Output::Softplus]
        .into_iter()
        .find(|known| output_name(*known) == output)
        .ok_or_else(|| format!("{output}: not an output"))?;
    // Every weight and bias stands in a `vec4<f32>(..)` or a `mat4x4<f32>(..)`
    // of a line that adds up a layer.
    let mut numbers = Vec::new();
    for line in wgsl.lines() {
        let line = line.trim();
        if !(line.starts_with("+ mat4x4") || line.contains(" = vec4<f32>(")) {
            continue;
        }
        let open = line.find(">(").ok_or("a line without numbers")? + 2;
        let close = open + line[open..].find(')').ok_or("numbers without an end")?;
        for text in line[open..close].split(',') {
            let text = text.trim();
            numbers.push(text.parse::<f32>().map_err(|e| format!("{text}: {e}"))?);
        }
    }
    let mut numbers = numbers.into_iter();
    let mut take = || numbers.next().ok_or("fewer numbers than the shape has");
    let mut layers = Vec::new();
    for pair in sizes.windows(2) {
        let (columns, rows) = (pair[0], pair[1]);
        let mut layer = Layer {
            columns,
            rows,
            weights: vec![0.0; columns * rows],
            biases: vec![0.0; rows],
        };
        for row in 0..rows.div_ceil(4) {
            for r in row * 4..row * 4 + 4 {
                let v = take()?;
                if let Some(bias) = layer.biases.get_mut(r) {
                    *bias = v;
                }
            }
            for c in 0..columns.div_ceil(4) * 4 {
                for r in row * 4..row * 4 + 4 {
                    let v = take()?;
                    if r < rows && c < columns {
                        layer.weights[r * columns + c] = v;
                    }
                }
            }
        }
        layers.push(layer);
    }
    if numbers.next().is_some() {
        return Err("more numbers than the shape has".into());
    }
    Ok(Network { layers, output })
}
