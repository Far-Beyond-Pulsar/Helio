# Local exposure

Helio's post-process (`helio-pass-postprocess`) applies a local exposure after the global one. It is on
by default. Shade under tree canopies, cloud shadows and other dark regions move toward middle grey,
and bright regions keep most of their exposure. There is no fill light to tune, no halo at
silhouettes, and no dark rim along soft shadow edges.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `local_exposure_shadow_contrast` | 0.5 | Contrast kept by regions darker than middle grey. 1 leaves shade as it is; a region 4 EV under grey is lifted by 4 × (1 − 0.5) = 2 EV. |
| `local_exposure_highlight_contrast` | 0.85 | Contrast kept by regions brighter than middle grey. A region 2 EV over grey is darkened by 0.3 EV. |
| `local_exposure_detail_strength` | 1.0 | Contrast within a region. At 1 the texture keeps its contrast; above 1 it is sharpened, below 1 flattened. |

All three at 1 turn the effect off. The GPU kernels then return at once, and `fs_uber` skips the lookup.

The defaults were tuned on voxel_craft after the flat shade fill was removed. Forest floor there sits
about 4 EV under sunlit grass; AgX punchy's toe shows that as near black, and 0.5 brings it to about
−2 EV, where it reads as shade. Sunlit grass sits near the pivot and keeps its exposure.

The settings live in `PostProcessSettings` and `GpuPostProcessUniforms` (bytes 192..204, which held the
removed post-process chromatic aberration). The post plugin's post-process volumes blend them
(`PostProcessProperty::LOCAL_EXPOSURE_*`, Pulsar-Native `plugins/vendor/post`). In the editor they are the
"Local Exposure" category of the camera and volume components. Their volume override group (`override_local_exposure`) defaults off,
like lens flare's: a volume placed for grading or fog does not replace the camera's local exposure.

`local_exposure_pivot` picks what regions are measured against. `Exposure` (the default) is the
luminance the frame's whole exposure brings to middle grey, compensation included. `MeteredAverage` is
auto exposure's metered average, held within its limits, without compensation, so a compensated picture still has its contrast
pulled toward the scene's own average; with manual exposure it is the same as `Exposure`.

## Film settings

All are off or at today's look by default; volumes and cameras set them.

| Setting | Default | Range | Meaning |
|---|---|---|---|
| `vignette_model` | `Radial` | `Radial`, `Natural` | `Natural` darkens scene light by 1 / (1 + s tan²θ)², θ the lens angle, before the tone curve. |
| `vignette_natural_strength` | 1.0 | 0 to 4 | s above; 1 is the cosine-fourth law. |
| `bloom_mode` | `Add` | `Add`, `Scatter` | `Scatter` uses no threshold: the picture is mixed with its blur by `bloom_intensity`. |
| `shadows_gain`, `midtones_gain`, `highlights_gain` | 1 | any | Gains on exposed scene light by tonal range, split at `shadows_max` and `highlights_min`. |
| `grain_scales_with_height` | off | on, off | `grain_size` counts pixels of a picture 1080 high. |

## What auto exposure meters

Auto exposure averages the log luminance of the picture between its 10th and 90th percentiles
(`cs_exposure`). `exposure_sky_weight` (0 to 1, the exposure category of the camera and volume
components) says how much a pixel of sky counts there. At 0 what stands before the sky is exposed for
itself: a planet, or a room with a bright window, keeps its brightness whatever is behind it, and over
dark ground the sky may burn out. At 1 the sky counts as any other pixel, as in a camera. Sky without
any light (space) never counts: a planet on black was once metered as half void and blown out. A picture
where nothing counts keeps its exposure.

## The tone curve after it

`tonemap_operator` picks the curve that takes the exposed picture to the display; AgX punchy is the
default. `FilmAdjustable` is a film curve whose parts are settings, for a look the fixed curves do not
give. It works on each channel by itself, on the log10 of its light:

| Setting | Default | Range | Meaning |
|---|---|---|---|
| `film_slope` | 0.88 | 0.4 to 1.5 | Steepness of the straight middle part. |
| `film_toe` | 0.55 | 0 to 0.8 | Share of the display's range the dark end takes; higher is deeper shade. |
| `film_shoulder` | 0.26 | 0 to 0.9 | Share the bright end takes to roll off; higher is softer. |
| `film_white_clip` | 0.04 | 0 to 0.2 | How far above white the shoulder aims; higher reaches white sooner. |

Middle grey stays at 0.18 (at the far corners of the ranges it falls to 0.171 at the lowest). Over the
whole of the ranges the curve only rises. Volumes blend the four with the other tone map settings.

`FilmWideGamut` takes the same four settings and applies the curve in ACEScg (AP1) primaries: the
light is white balanced first (daylight from 4000 K up, adapted to D65), graded there in the order
saturation, contrast around 0.18, gamma, gain and offset, then given the published ACES glow, red
modifier and blue light artifact correction (0.6 of it, undone after the curve) with a desaturation
of 0.96 before the curve and 0.93 after. A curve per Rec.709 channel makes a dark colour purer the
darker it is, so bluish shade turns bluer; in the wide space it keeps its hue. It costs a few matrix
products a pixel in the same pass.

## How it works

1. **Pivot.** EVs are measured from the scene luminance that the frame's exposure brings to middle grey
   (0.18) at the tone curve's input. Auto exposure's adapted mean sits at the pivot. Manual exposure and
   `tonemap_exposure` are included.
2. **Grid** (`cs_local_exposure_grid`). This builds a bilateral grid over screen position and log2
   luminance. The screen is split into 32 rows of square cells (57 × 32 at 16:9). Each cell has 24
   luminance bins of 1 EV, covering −13 to +10 EV from the pivot. One workgroup per cell takes a
   16 × 16 lattice of bilinear taps of the HDR input. Each tap is split between its two nearest bins,
   in integer workgroup atomics.
3. **Blur** (`cs_local_exposure_blur`). A binomial blur runs over the grid: 1 4 6 4 1 across cells and
   1 2 1 across bins. Each bin then holds the mean EV of the nearby pixels about as bright as it (range
   sigma about 1 EV, support ±3 EV). Pixels across a strong edge, such as a canopy against the sky or
   shade against sunlit ground, sit in other bins, so they do not mix.
4. **Curves** (`cs_local_exposure_curve`). Each cell gets a tone curve over its bins. Each bin's mean is
   scaled toward the pivot by the shadow or highlight contrast, and the bin's offset from that mean by
   the detail strength.
   - Taken pixel by pixel, the mean jumps from one region to the other across a penumbra: pixels a
     little darker than sunlight average with the shade. A brighter pixel could then come out darker
     than its neighbour, which shows as a dark rim along soft shadow edges (gradient reversal).
   - Each cell's curve is therefore made non-decreasing, with a minimum slope of 0.2, by weighted
     isotonic regression (pool adjacent violators).
   - Well-populated bins (the real regions) keep their values; the sparse bins between regions are
     pooled.
   - The curves are stored as gains in EV in an `Rgba16Float` 3D texture.
5. **Slice** (`fs_uber`). Each pixel samples the curves trilinearly at its screen position and its own
   EV. Interpolating non-decreasing curves keeps them non-decreasing, so a brighter input never comes
   out darker.

Nothing is carried between frames, so a still camera gives a still result. Bloom and the lens
response keep the global exposure.

Local exposure scales all three colour channels by the same factor, so it never changes hue.

## Cost

These are GPU timestamps on an RTX 3060, measured 2026-10-21 before the object kinds left Helio
(`indoor_cathedral_hlfs --capture` with
`HLFS_POSTPROCESS_COMPUTE_TIMINGS`, `HLFS_POSTPROCESS_TIMINGS`, `HLFS_RESOLUTION`, and
`HLFS_NO_LOCAL_EXPOSURE` for the off case; that example and its capture
harness were deleted with HLFS in r6).

| | 1080p | 4K |
|---|---|---|
| Grid, blur and curves (off: early-out dispatches) | 0.096 ms (0.013) | 0.155 ms (0.013) |
| `fs_uber` increase | +0.019 ms | +0.073 ms |
| Total | ~0.10 ms | ~0.23 ms |

In voxel_craft at 1920 × 1080 (`VOXEL_CRAFT_TIMINGS=120`), the PostProcess pass goes from 0.113 ms to
0.204 ms.

## Tests

`local_exposure_tests.rs` runs the production kernels on a GPU and checks that:

- A dark half beside a bright half moves each half toward middle grey by its own contrast, all the way
  to the edge (no halo).
- A uniform image metered to its own mean is unchanged.
- Contrasts of 1 change nothing.
- A fine texture inside a region keeps its contrast.
- Across soft shadow edges (shade 2–8 EV deep, penumbrae of 4–48 pixels), a sweep of input luminances
  at every position never gives a darker output for a brighter input. Without the isotonic pooling
  this test fails.

`abi_tests.rs` builds the uber shader against the Rust uniform layout. The post plugin's own
`abi_tests.rs` checks that its resolver blends the three properties like its Rust blender, and onto
their own bytes.
