//! Writes the frame's sampling masks where the spine embeds them.
//!
//! ```text
//! cargo run --release -p helio-sampling-gen [-- --out <dir>]
//! ```
//!
//! `<dir>` defaults to `helio-spine/assets` beside this crate. Prints each
//! mask's spectral measures and how long it took. The masks depend only on
//! the crate's constants ([`helio_sampling_gen::SEED`] and the rest): the
//! same bytes on every machine.

use std::path::PathBuf;
use std::time::Instant;

use helio_sampling_gen::{
    channel, scalar, spatial_low_band, temporal_low_band, vec2, Dims, SEED, VEC2_PASSES,
};

// A developer's generator: writes this repository's sources (std-fs-allowed.txt).
#[allow(clippy::disallowed_methods)]
fn main() {
    let mut out = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../helio-spine/assets");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out = PathBuf::from(args.next().expect("--out takes a directory")),
            other => panic!("unknown argument {other} (takes --out <dir>)"),
        }
    }
    std::fs::create_dir_all(&out).expect("the output directory");
    let dims = Dims::FRAME;
    let report = |name: &str, mask: &[u8], channels: usize, started: Instant| {
        for c in 0..channels {
            let values = channel(mask, channels, c);
            println!(
                "{name} channel {c}: low band space {:.4}, time {:.4} (white noise 1)",
                spatial_low_band(&values, dims),
                temporal_low_band(&values, dims)
            );
        }
        println!(
            "{name}: {} bytes in {:.1} s",
            mask.len(),
            started.elapsed().as_secs_f64()
        );
    };

    let started = Instant::now();
    let mask = scalar(dims, SEED);
    report("scalar", &mask, 1, started);
    std::fs::write(out.join("frame_sampling_scalar.bin"), &mask).expect("writing the scalar mask");

    let started = Instant::now();
    let mask = vec2(dims, SEED, VEC2_PASSES);
    report("vec2", &mask, 2, started);
    std::fs::write(out.join("frame_sampling_vec2.bin"), &mask).expect("writing the vec2 mask");
}
