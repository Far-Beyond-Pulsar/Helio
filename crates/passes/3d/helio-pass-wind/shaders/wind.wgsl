//!use frame_wind
//!use frame_wind_resolve
// Where the gusts are in this frame: from the last word on them, the frame's
// clock carries them on.

@group(0) @binding(0) var<storage, read> level: array<WindRow>;
@group(0) @binding(1) var<uniform> frame: WindFrame;
@group(0) @binding(2) var<storage, read_write> wind: FrameWind;

struct Heard {
    epoch: u32,
    /// The frame's clock when it came.
    at: f32,
}
@group(0) @binding(3) var<storage, read_write> heard: Heard;

@compute @workgroup_size(1)
fn cs_wind() {
    let row = level[0];
    if row.epoch != heard.epoch {
        heard = Heard(row.epoch, frame.time);
    }
    let since = frame.time - select(heard.at, 0.0, row.epoch == 0u);
    wind = wind_frame(row, frame, since);
}
