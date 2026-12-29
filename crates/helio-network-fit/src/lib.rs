//! Small networks in shaders, in one place: a function too costly to compute
//! in a frame (light scattered many times in a cloud, a table with too many
//! sides) is computed offline by its owner, and a few hundred numbers fitted
//! to it stand in for it.
//!
//! A network ships as a generated `.wgsl` file ([`Network::wgsl`]): one
//! function of plain numbers, its weights constants in it. A pass declares it
//! with `helio_core::wgsl_snippet!` and calls it like any other function: no
//! binding, no buffer, no upload, and hot reload as for every shader. The file
//! is the only copy of the weights: [`Network::read`] takes them back from it,
//! for tests and for training on.
//!
//! Who owns what:
//! - **This crate**: the network's shape, how it is trained and scored, how it
//!   is evaluated here and in WGSL, and the file.
//! - **The owner of the function** (a plugin): the shader code that makes the
//!   inputs, used by the frame and by the training alike, so the two cannot
//!   drift apart; the examples (inputs, and the truth beside them), and the
//!   generated file. Its generator is a developer's tool, not part of a frame.
//!
//! Every network an owner ships is held to a test against its truth.
//!
//! How a device evaluates it is [`wgsl`]'s alone to change, for every user at
//! once: 4x4 matrices today, which every device runs.

mod fit;
mod wgsl;

pub use fit::{fit, Examples, Fit, Schedule};

/// What a network's last layer goes through. None gives a negative number but
/// [`Output::Linear`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    /// Nothing.
    Linear,
    /// `max(v, 0)²`: light and other amounts that span decades. A dim value
    /// weighs about as much as a bright one, and noise in the examples (a path
    /// traced truth) averages out.
    Square,
    /// `log(1 + eᵛ)`, at most 64.
    Softplus,
}

/// The slope of a hidden unit below zero.
pub const LEAK: f32 = 0.01;

/// The values a [`Output::Softplus`] output stops at.
pub(crate) const SOFTPLUS_MOST: f32 = 64.0;

/// A layer: `rows` outputs of `columns` inputs, `weights` row by row.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    pub columns: usize,
    pub rows: usize,
    pub weights: Vec<f32>,
    pub biases: Vec<f32>,
}

/// A fully connected network: layers with leaky rectifiers between them.
#[derive(Clone, Debug, PartialEq)]
pub struct Network {
    pub layers: Vec<Layer>,
    pub output: Output,
}

impl Network {
    pub fn inputs(&self) -> usize {
        self.layers[0].columns
    }

    pub fn outputs(&self) -> usize {
        self.layers[self.layers.len() - 1].rows
    }

    /// The numbers it holds.
    pub fn numbers(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| layer.weights.len() + layer.biases.len())
            .sum()
    }

    /// What the WGSL function gives for `inputs`.
    pub fn evaluate(&self, inputs: &[f32]) -> Vec<f32> {
        assert_eq!(inputs.len(), self.inputs());
        let mut values = inputs.to_vec();
        for (k, layer) in self.layers.iter().enumerate() {
            values = layer
                .weights
                .chunks(layer.columns)
                .zip(&layer.biases)
                .map(|(row, bias)| bias + row.iter().zip(&values).map(|(w, v)| w * v).sum::<f32>())
                .collect();
            if k + 1 < self.layers.len() {
                values.iter_mut().for_each(|v| *v = v.max(LEAK * *v));
            }
        }
        values.iter().map(|v| self.output.of(*v)).collect()
    }

    /// The network as a WGSL file holding `fn name`, which takes the inputs in
    /// `vec4`s (the last one's spare lanes unread) and gives the outputs in a
    /// `vec4` (its spare lanes 0). `about` says what it stands for and
    /// `regenerate` how to make the file again.
    pub fn wgsl(&self, name: &str, about: &str, regenerate: &str) -> String {
        wgsl::write(self, name, about, regenerate)
    }

    /// The network in a file [`Self::wgsl`] wrote.
    pub fn read(wgsl: &str) -> Result<Self, String> {
        wgsl::read(wgsl)
    }
}

impl Output {
    fn of(self, v: f32) -> f32 {
        match self {
            Self::Linear => v,
            Self::Square => v.max(0.0) * v.max(0.0),
            Self::Softplus => (v.max(0.0) + (-v.abs()).exp().ln_1p()).min(SOFTPLUS_MOST),
        }
    }
}
