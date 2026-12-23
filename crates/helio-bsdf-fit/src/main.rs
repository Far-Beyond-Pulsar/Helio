//! Writes the frame's specular and sheen albedo fits into `surface_bsdf.wgsl`.
//!
//! ```text
//! cargo run --release -p helio-bsdf-fit [-- --file <surface_bsdf.wgsl>]
//! ```
//!
//! The file defaults to `helio-frame-api/src/shaders/surface_bsdf.wgsl`
//! beside this crate; the regions between `helio_bsdf_fit::BEGIN` and `END`
//! and `helio_bsdf_fit::sheen`'s are replaced (they must be there). Prints each
//! fit's bound on its check grid.

use std::path::PathBuf;
use std::time::Instant;

// A developer's generator: rewrites this repository's sources (std-fs-allowed.txt).
#[allow(clippy::disallowed_methods)]
fn main() {
    let mut file = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../helio-frame-api/src/shaders/surface_bsdf.wgsl");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--file" => file = PathBuf::from(args.next().expect("--file takes a path")),
            other => panic!("unknown argument {other} (takes --file <path>)"),
        }
    }
    let started = Instant::now();
    let fit = helio_bsdf_fit::fit();
    println!(
        "fit in {:.1} s: iso bound {} ({} terms), aniso bound {} ({} terms), means degree {}",
        started.elapsed().as_secs_f64(),
        fit.bound,
        helio_bsdf_fit::terms().len(),
        fit.aniso_bound,
        helio_bsdf_fit::aniso_terms().len(),
        helio_bsdf_fit::AVERAGE_DEGREE
    );
    let sheen = helio_bsdf_fit::sheen::fit();
    println!("sheen bound {}", sheen.bound);
    let text = std::fs::read_to_string(&file).expect("reading surface_bsdf.wgsl");
    // The file's own line endings (a Windows checkout's are CRLF).
    let ended = |generated: String| {
        if text.contains("\r\n") {
            generated.replace('\n', "\r\n")
        } else {
            generated
        }
    };
    let old = helio_bsdf_fit::region(&text).expect("the file has no generated region");
    let old_sheen =
        helio_bsdf_fit::sheen::region(&text).expect("the file has no generated sheen region");
    let new = text
        .replacen(old, &ended(helio_bsdf_fit::wgsl(&fit)), 1)
        .replacen(old_sheen, &ended(helio_bsdf_fit::sheen::wgsl(&sheen)), 1);
    std::fs::write(&file, new).expect("writing surface_bsdf.wgsl");
    println!("wrote {}", file.display());
}
