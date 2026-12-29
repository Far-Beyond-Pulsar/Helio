//! Training: Adam over shuffled batches, the same result every run.

use crate::{Layer, Network, Output, LEAK};

/// Inputs below this spread are only shifted: a constant one says nothing, and
/// scaling it up would let the network lean on it.
const LEAST_SPREAD: f32 = 0.01;
/// Roots of a squared output (whose mean is 1) that count alike: what is
/// wanted has no root to steer by near zero.
const LEAST_ROOT: f32 = 0.1;

/// What a network is fitted to and scored on: `rows` of inputs, with the true
/// outputs of each and how much it counts.
#[derive(Clone, Debug, Default)]
pub struct Examples {
    pub inputs: Vec<f32>,
    pub outputs: Vec<f32>,
    pub weights: Vec<f32>,
    /// The case each row is from (a sky, a volume). A case is held out whole:
    /// rows of one case resemble each other, and a score on a row's
    /// neighbours says nothing about the next game's.
    pub cases: Vec<u32>,
}

impl Examples {
    pub fn push(&mut self, case: u32, inputs: &[f32], outputs: &[f32], weight: f32) {
        assert!(
            inputs
                .iter()
                .chain(outputs)
                .chain([&weight])
                .all(|v| v.is_finite()),
            "an example of case {case} is not finite"
        );
        self.inputs.extend_from_slice(inputs);
        self.outputs.extend_from_slice(outputs);
        self.weights.push(weight);
        self.cases.push(case);
    }

    pub fn rows(&self) -> usize {
        self.weights.len()
    }

    fn row(&self, row: usize) -> (&[f32], &[f32]) {
        let (i, o) = (
            self.inputs.len() / self.rows(),
            self.outputs.len() / self.rows(),
        );
        (&self.inputs[row * i..][..i], &self.outputs[row * o..][..o])
    }

    /// The rows whose case `keep` keeps.
    pub fn of(&self, keep: impl Fn(u32) -> bool) -> Self {
        let mut kept = Self::default();
        for row in (0..self.rows()).filter(|row| keep(self.cases[*row])) {
            let (inputs, outputs) = self.row(row);
            kept.push(self.cases[row], inputs, outputs, self.weights[row]);
        }
        kept
    }

    /// How far `network` is off on average, as a share of the true outputs'
    /// mean, for each output.
    pub fn error(&self, network: &Network) -> Vec<f32> {
        let mut off = vec![0.0f64; network.outputs()];
        let mut whole = off.clone();
        for row in 0..self.rows() {
            let (inputs, truth) = self.row(row);
            let weight = f64::from(self.weights[row]);
            for (k, given) in network.evaluate(inputs).into_iter().enumerate() {
                off[k] += weight * f64::from((given - truth[k]).abs());
                whole[k] += weight * f64::from(truth[k].abs());
            }
        }
        off.iter()
            .zip(&whole)
            .map(|(off, whole)| (off / whole.max(1e-30)) as f32)
            .collect()
    }
}

/// How long a network trains.
#[derive(Clone, Copy, Debug)]
pub struct Schedule {
    /// Times over the examples.
    pub epochs: u32,
    /// Rows a step sees.
    pub batch: usize,
    /// The first step's rate; it falls to nothing along a cosine.
    pub rate: f32,
    /// Networks trained from different starts, at once. The one nearest its
    /// training examples is kept: the held-out ones have no say.
    pub starts: u32,
}

impl Default for Schedule {
    fn default() -> Self {
        Self {
            epochs: 150,
            batch: 512,
            rate: 0.006,
            starts: 4,
        }
    }
}

/// A trained network and its error ([`Examples::error`]) on what it was
/// trained on and on what it never saw.
#[derive(Clone, Debug)]
pub struct Fit {
    pub network: Network,
    pub trained: Vec<f32>,
    pub held_out: Vec<f32>,
}

/// Uniform numbers in [0, 1), the same every run (xorshift64*).
struct Draws(u64);

impl Draws {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32
    }

    fn normal(&mut self) -> f32 {
        let radius = (-2.0 * (1.0 - self.next()).ln()).sqrt();
        radius * (std::f32::consts::TAU * self.next()).cos()
    }
}

/// Trains a network with `hidden` units in its hidden layers on the cases
/// `held_out` does not name, and scores it on both.
pub fn fit(
    examples: &Examples,
    hidden: &[usize],
    output: Output,
    schedule: Schedule,
    held_out: impl Fn(u32) -> bool,
) -> Fit {
    let training = examples.of(|case| !held_out(case));
    let held = examples.of(&held_out);
    assert!(
        training.rows() > 0 && held.rows() > 0,
        "examples to train on and to hold out"
    );
    let (network, trained) = std::thread::scope(|scope| {
        let starts: Vec<_> = (0..schedule.starts)
            .map(|start| {
                let training = &training;
                scope.spawn(move || {
                    let network = train(training, hidden, output, schedule, start);
                    let error = training.error(&network);
                    (network, error)
                })
            })
            .collect();
        starts
            .into_iter()
            .map(|start| start.join().expect("a training thread"))
            .min_by(|a, b| a.1.iter().sum::<f32>().total_cmp(&b.1.iter().sum::<f32>()))
            .expect("one start at least")
    });
    Fit {
        held_out: held.error(&network),
        network,
        trained,
    }
}

/// A number being trained, with Adam's two running means.
#[derive(Clone, Copy, Default)]
struct Trained {
    value: f32,
    slope: f32,
    mean: f32,
    square: f32,
}

fn train(
    rows: &Examples,
    hidden: &[usize],
    output: Output,
    schedule: Schedule,
    start: u32,
) -> Network {
    let count = rows.rows();
    let (inputs, outputs) = (rows.inputs.len() / count, rows.outputs.len() / count);
    // The network sees each input about 0 with a spread of 1, and gives each
    // output about 1: both are folded into its first and last layers after.
    let spread: Vec<(f32, f32)> = (0..inputs)
        .map(|k| {
            let of = |f: &dyn Fn(f64) -> f64| {
                (0..count)
                    .map(|r| f(f64::from(rows.inputs[r * inputs + k])))
                    .sum::<f64>()
                    / count as f64
            };
            let mean = of(&|v| v);
            let deviation = of(&|v| (v - mean).powi(2)).sqrt() as f32;
            (
                mean as f32,
                if deviation < LEAST_SPREAD {
                    1.0
                } else {
                    deviation
                },
            )
        })
        .collect();
    let scale: Vec<f32> = (0..outputs)
        .map(|k| match output {
            // A softplus cannot be scaled from within.
            Output::Softplus => 1.0,
            _ => {
                let mean = (0..count)
                    .map(|r| f64::from(rows.outputs[r * outputs + k].abs()))
                    .sum::<f64>();
                ((mean / count as f64) as f32).max(1e-12)
            }
        })
        .collect();
    let seen: Vec<f32> = rows
        .inputs
        .chunks(inputs)
        .flat_map(|row| {
            row.iter()
                .zip(&spread)
                .map(|(v, (mean, deviation))| (v - mean) / deviation)
        })
        .collect();
    let wanted: Vec<f32> = rows
        .outputs
        .chunks(outputs)
        .flat_map(|row| row.iter().zip(&scale).map(|(v, scale)| v / scale))
        .collect();
    let heaviest = rows
        .weights
        .iter()
        .fold(0.0f32, |a, b| a.max(*b))
        .max(1e-12);

    let mut draws =
        Draws(0x9E37_79B9_7F4A_7C15 ^ (u64::from(start) + 1).wrapping_mul(0xD134_2543_DE82_EF95));
    let sizes: Vec<usize> = [&[inputs], hidden, &[outputs]].concat();
    // Each layer's weights row by row, then its biases.
    let mut layers: Vec<Vec<Trained>> = sizes
        .windows(2)
        .enumerate()
        .map(|(k, pair)| {
            let (columns, units) = (pair[0], pair[1]);
            let last = k + 2 == sizes.len();
            (0..units * (columns + 1))
                .map(|i| Trained {
                    value: if i < units * columns {
                        draws.normal() * (2.0 / columns as f32).sqrt()
                    } else if last {
                        0.3
                    } else {
                        0.0
                    },
                    ..Default::default()
                })
                .collect()
        })
        .collect();
    let mut order: Vec<usize> = (0..count).collect();
    let mut values: Vec<Vec<f32>> = sizes.iter().map(|size| vec![0.0; *size]).collect();
    let mut slopes = values.clone();
    let (mut fade, mut fade_square) = (1.0f32, 1.0f32);
    for epoch in 0..schedule.epochs {
        let along = epoch as f32 / schedule.epochs as f32;
        let rate = schedule.rate * 0.5 * (1.0 + (std::f32::consts::PI * along).cos()) + 1e-5;
        for i in (1..count).rev() {
            order.swap(i, (draws.next() * (i + 1) as f32) as usize);
        }
        for batch in order.chunks(schedule.batch) {
            for &row in batch {
                values[0].copy_from_slice(&seen[row * inputs..][..inputs]);
                for (k, layer) in layers.iter().enumerate() {
                    let (before, after) = values.split_at_mut(k + 1);
                    let (from, to) = (&before[k], &mut after[0]);
                    let (weights, biases) = layer.split_at(from.len() * to.len());
                    for (unit, value) in to.iter_mut().enumerate() {
                        let sum = weights[unit * from.len()..][..from.len()]
                            .iter()
                            .zip(from)
                            .map(|(w, v)| w.value * v)
                            .sum::<f32>()
                            + biases[unit].value;
                        *value = if k + 1 < sizes.len() - 1 {
                            sum.max(LEAK * sum)
                        } else {
                            sum
                        };
                    }
                }
                let share = 2.0 * rows.weights[row] / heaviest / batch.len() as f32;
                let last = sizes.len() - 1;
                for k in 0..outputs {
                    let raw = values[last][k];
                    let want = wanted[row * outputs + k];
                    slopes[last][k] = share
                        * match output {
                            Output::Softplus => {
                                (Output::Softplus.of(raw) - want) / (1.0 + (-raw).exp())
                            }
                            // As steep as to the root of what is wanted, but
                            // level where the value is its mean: the mean of
                            // the roots of noisy examples is below it.
                            Output::Square => {
                                0.5 * (raw * raw.abs() - want) / raw.abs().max(LEAST_ROOT)
                            }
                            Output::Linear => raw - want,
                        };
                }
                for (k, layer) in layers.iter_mut().enumerate().rev() {
                    let (before, after) = slopes.split_at_mut(k + 1);
                    let (from, to) = (&mut before[k], &after[0]);
                    let columns = from.len();
                    from.fill(0.0);
                    let (weights, biases) = layer.split_at_mut(columns * to.len());
                    for (unit, slope) in to.iter().enumerate() {
                        biases[unit].slope += slope;
                        for (column, weight) in
                            weights[unit * columns..][..columns].iter_mut().enumerate()
                        {
                            from[column] += weight.value * slope;
                            weight.slope += values[k][column] * slope;
                        }
                    }
                    for (slope, value) in from.iter_mut().zip(&values[k]) {
                        // A hidden value is below zero where its sum was.
                        if k > 0 && *value < 0.0 {
                            *slope *= LEAK;
                        }
                    }
                }
            }
            fade *= 0.9;
            fade_square *= 0.999;
            for number in layers.iter_mut().flatten() {
                number.mean = 0.9 * number.mean + 0.1 * number.slope;
                number.square = 0.999 * number.square + 0.001 * number.slope * number.slope;
                number.value -= rate * (number.mean / (1.0 - fade))
                    / ((number.square / (1.0 - fade_square)).sqrt() + 1e-8);
                number.slope = 0.0;
            }
        }
    }

    let mut network = Network {
        layers: layers
            .iter()
            .zip(sizes.windows(2))
            .map(|(layer, pair)| {
                let (weights, biases) = layer.split_at(pair[0] * pair[1]);
                Layer {
                    columns: pair[0],
                    rows: pair[1],
                    weights: weights.iter().map(|w| w.value).collect(),
                    biases: biases.iter().map(|b| b.value).collect(),
                }
            })
            .collect(),
        output,
    };
    let first = &mut network.layers[0];
    for (row, bias) in first.weights.chunks_mut(inputs).zip(&mut first.biases) {
        for (weight, (mean, deviation)) in row.iter_mut().zip(&spread) {
            *weight /= deviation;
            *bias -= *weight * mean;
        }
    }
    let last = network.layers.last_mut().expect("a layer");
    for ((row, bias), scale) in last
        .weights
        .chunks_mut(last.columns)
        .zip(&mut last.biases)
        .zip(&scale)
    {
        let by = if output == Output::Square {
            scale.sqrt()
        } else {
            *scale
        };
        row.iter_mut().for_each(|weight| *weight *= by);
        *bias *= by;
    }
    network
}
