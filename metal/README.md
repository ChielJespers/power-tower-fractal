# Metal port (`powertower-metal`)

Native Apple Silicon port of the CUDA power-tower fractal renderers
(`main.cu`, `linzoom.cu`, `color.cu`). The GPU kernels are rewritten as
Metal Shading Language compute shaders (`Shaders.metal`), compiled at
runtime — no Xcode or offline Metal toolchain is needed, only the Command
Line Tools (`swiftc`).

## Build

```sh
make -C .. metal      # or: make (in this directory)
```

Produces `metal/powertower-metal`. Run `powertower-metal --help` for the CLI.

## Commands

| command    | origin    | default output                  |
|------------|-----------|---------------------------------|
| `single`   | main.cu   | `output/ZoomSpiral5.png`        |
| `linzoom`  | linzoom.cu| `video6/ZoomSpiral%05d.png`     |
| `color`    | color.cu  | `ZoomIslesharp.png`             |
| `selftest` | —         | GPU DF math vs CPU doubles      |

CLI options mirror the original programs' arguments (`--sharpness`,
`--max-iter`, `--center`, `--epsilon(1/N)`, `--domain`, `--precision`,
`--frames`, `--frame`, `--out TEMPLATE`). Defaults match the CUDA hosts
exactly; see `--help`.

`Shaders.metal` is located by searching, in order: `--shaders PATH`,
`./Shaders.metal`, next to the executable, `../` relative to the
executable.

## Precision strategy

The original CUDA kernels use 64-bit `double` throughout. MSL has no
`double`, so the port emulates it with a **double-float**: a pair of floats
`(hi, lo)` with ~48-bit effective mantissa, using TwoSum and a
hardware-fused-multiply-add TwoProduct (with a Dekker-splitting fallback,
`DF_TWO_PROD_FMA`) plus DF transcendentals (frexp / k-split range reduction
+ series). This covers deep zooms to roughly 14 decimal digits. The FMA
TwoProduct is ~1.3× faster end-to-end than Dekker splitting (measured on
Apple M5 Pro) with bit-identical output. `cos`/`sin` share a two-stage
argument reduction: a modulo-2π reduction, then a quadrant fold to
[-π/4, π/4] with a branchless transform. The shorter argument range lets
the Horner series stop at 9 coefficients each (truncation ~2e-18, below
the DF noise floor) instead of 16/15 over the full [-π, π] range — ~1.25×
faster end-to-end and slightly more accurate than the single-stage
reduction (deep-zoom output stays byte-identical).

When a domain is coarse enough that plain float32 pixel coordinates are
unambiguous (pixel step comfortably larger than the float32 resolution at
the domain's coordinate scale), the host automatically selects the plain
**float32 kernels** instead — they are much faster. Override with `--df`
(always double-float) or `--fast` (always float32). `linzoom` decides
per-frame, so early coarse frames render in float32 automatically.

## Known divergences from the CUDA originals

- **Precision**: 48-bit DF vs 53-bit `double`. Pixel coordinates near the
  center are always distinct, but after ~20+ iterations of the chaotic
  map, trajectories amplified beyond ~2^48 differ from CUDA. In practice
  this shows up as isolated single-pixel shade differences in chaotic
  regions (typically well under 0.5% of pixels in deep zooms); structures,
  islands and spirals are identical.
- **`exp` overflow**: CUDA doubles saturate at ~1.8e308; the DF path caps
  at ~1e15 (`EXP_CAP_V`). This only affects pixels that escape via
  `powerRe > 700` anyway (escape tested before `exp` is used), plus the
  extra-k loop of convergence coloring, where such pixels may get a
  different cycle color than on CUDA. Both outcomes are chaotic-regime
  noise.
- **`exp` underflow**: input < −87 returns 0 instead of a denormal.
  Measure-zero set; same reasoning.
- **Extreme `cos`/`sin` arguments** (|x| ≳ 1e13, only reachable far inside
  the escaping regime): the DF input itself carries only ~48 significant
  bits at that magnitude, so the true residue mod 2π is unknowable —
  reduction produces finite, noisy results, analogous to the
  double-precision noise CUDA exhibits in the same regime. A second wrap
  stage guarantees the power series stay finite for any finite input.
- **Image placement** follows the originals' `x = T % H`, `y = T / H`
  indexing (a latent quirk of the CUDA hosts) and clips out-of-range
  pixels exactly as `gdImageSetPixel` did, so non-square domains drop
  pixels identically.

## Self-test

```sh
powertower-metal selftest
```

Checks: (1) Swift ↔ MSL `Params` struct layout via the `paramcheck`
kernel; (2) every DF transcendental/arithmetic op against CPU doubles on
well-conditioned inputs (tolerances 1e-10 … 1e-12), plus special-value
semantics (log(0) = −inf, log(neg) = nan, exp caps, atan2 quadrant and
signed-zero behavior, sqrt nan propagation). The report shows the max error
in separate columns for well-conditioned and extreme inputs. Synthetic test
vectors with extreme magnitudes (|v| > 1e20 or 0 < |v| < 1e-20) get a
coarse 1e-7 tolerance: the GPU flushes subnormal results of ordinary
arithmetic, which degrades DF intermediates in that regime. The renderer
never operates there (iteration components stay well inside; `exp` caps at
1e15).

## Verified fidelity

`single` (main.cu defaults, deep zoom) was compared pixel-by-pixel against
a pure-Python `cmath` double reference: **97.4% exact RGB matches**, with
the remainder isolated single-pixel differences scattered in both
converged↔escaped directions — the expected signature of 48-bit vs 53-bit
chaotic amplification. A shallow-zoom variant matches 99.9%, and forcing
the float32 kernel (`--fast`) drops to 82%, confirming the DF path is the
high-fidelity one.

The quadrant-fold `cis` was verified against the pre-fold build: deep-zoom
(`--epsilon 1e-9`) and color renders are byte-identical; on the default view
1.9% of pixels flip at chaotic boundaries (expected when the series rounding
changes). Adjudicating exactly those flipped pixels against the pure-double
reference, the folded build matches slightly better — 5,290 vs 5,225
exact-RGB wins, 98.96% vs 98.95% full-image match. A dedicated cis probe
(dense sweep, exact π/4 boundaries, large magnitudes, specials) confirms the
fold is strictly more accurate: 5.4e-14 vs 6.8e-14 max error over the sweep,
identical at boundaries and in the noisy large-|x| regime.