// The frame's wind from what is said of it (helio_frame_api::wind), for the
// passes that write a `FrameWind`. Needs `frame_wind`.

/// What is said of a wind (`helio_frame_api::wind::WindRow`).
struct WindRow {
    velocity: vec3<f32>,
    gusts: f32,
    /// Where the gusts go, m/s.
    travel: vec3<f32>,
    /// Metres between two of them.
    size: f32,
    /// How far they had gone when this was said, m.
    carried: vec3<f32>,
    /// Which word this is. 0: none, there is no wind.
    epoch: u32,
    /// How far the wind had taken the air, m.
    blown: vec3<f32>,
    _pad: f32,
}

/// The frame, as `helio_frame_api::wind::WindFrame` writes it.
struct WindFrame {
    /// The frame's origin: whole metres, and the rest of one.
    origin: vec3<i32>,
    time: f32,
    origin_part: vec3<f32>,
    /// Seconds since the frame before.
    passed: f32,
}

// How wide the patches are to the gusts, and how much faster they go.
const WIND_PATCH_SIZE: i32 = 4;
const WIND_PATCH_SPEED: f32 = 1.4;

fn wind_floor_div(a: vec3<i32>, b: i32) -> vec3<i32> {
    let r = a % vec3<i32>(b);
    return a / b - select(vec3<i32>(0), vec3<i32>(1), r < vec3<i32>(0));
}

fn wind_scale(row: WindRow, frame: WindFrame, size: i32, faster: f32, since: f32) -> WindScale {
    let gone = row.carried * faster;
    let more = row.travel * (since * faster);
    let whole = floor(gone);
    let whole_more = floor(more);
    let metres = frame.origin - vec3<i32>(whole) - vec3<i32>(whole_more);
    let cell = wind_floor_div(metres, size);
    let rest = vec3<f32>(metres - cell * size) + frame.origin_part - (gone - whole) - (more - whole_more);
    return WindScale(
        cell, f32(size), rest / f32(size), 0.0,
        row.travel * (faster * frame.passed / f32(size)), 0.0);
}

/// `row`'s wind in this frame, `since` seconds after what it says.
fn wind_frame(row: WindRow, frame: WindFrame, since: f32) -> FrameWind {
    let size = max(i32(round(row.size)), 1);
    return FrameWind(row.velocity, select(0.0, row.gusts, row.size > 0.0), array<WindScale, 2>(
        wind_scale(row, frame, size, 1.0, since),
        wind_scale(row, frame, size * WIND_PATCH_SIZE, WIND_PATCH_SPEED, since)),
        row.blown + row.velocity * since, select(0.0, 1.0, row.epoch != 0u));
}
