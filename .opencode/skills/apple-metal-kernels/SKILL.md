---
name: Apple Metal Kernels
description: Write, verify, and benchmark Metal Shading Language (MSL) compute kernels on macOS Apple Silicon without Xcode. Use when porting CUDA/CPU kernels to Metal, building double-float or other high-precision GPU arithmetic, or A/B-verifying a shader change. Covers runtime shader compilation, the mandatory mathMode = .safe rule, FMA TwoProduct, argument-reduction series shortening, multi-process concurrency limits, and the verification playbook.
---

# Apple Metal Kernels

Workflow for writing, verifying, and benchmarking MSL compute kernels on
macOS Apple Silicon without Xcode. Distilled from porting a double-float
power-tower fractal renderer from CUDA to Metal; `metal/` in this repo is a
complete worked example (`Shaders.metal` = kernel, `main.swift` = host,
selftest, CLI).

## Setup: runtime compilation, no Xcode

- Build the host with `swiftc` (or `clang++`); no `.xcodeproj`, no cmake.
- Compile the shader at runtime from a source string or file:

  ```swift
  let opts = MTLCompileOptions()
  opts.mathMode = .safe          // REQUIRED for error-compensating math
  let library = try device.makeLibrary(source: source, options: opts)
  ```

- Keep shader source in a separate `.metal` file loaded at runtime. This
  makes A/B testing shader revisions possible with the *same* binary
  (expose a `--shaders <path>` override flag; see
  `references/verification.md`).

## Hard rule: mathMode = .safe

The default "fast" math mode lets the compiler reassociate float
arithmetic. For kernels using error-compensating arithmetic (TwoSum /
TwoProduct / Kahan / double-float), fast mode algebraically *annihilates
the error terms* — output still looks plausible, but every DF operation
silently degrades to plain float32. Always set `opts.mathMode = .safe`
when compiling such shaders. (`metal/main.swift` sets it at load time;
the comment there explains the failure mode.)

## Precision: double-float (DF) on Apple GPUs

- Apple GPU fp64 is severely rate-limited — and some Apple GPU paths
  (e.g. OpenCL on Apple GPUs) reject fp64 entirely. DF pairs
  `{float hi, float lo}` (~48-bit mantissa) are the portable
  high-precision route; they cover deep zooms to roughly 14 decimal
  digits.
- Building blocks (all in `metal/Shaders.metal`):
  - **TwoSum (Knuth)** for `df_add` — exact, no FMA needed.
  - **TwoProduct via hardware FMA**: `p = a.hi*b.hi; e = fma(a.hi, b.hi,
    -p); ...` — the exact product residual in one operation instead of
    Dekker splitting's ~10. Measured 1.33× end-to-end, bit-identical
    output. Requires safe math mode.
- NaN/inf semantics are not guaranteed to propagate the way you expect;
  guard explicitly (magnitude/`isnan` checks before series reductions)
  and test specials — NaN, ±inf, 0 — as first-class cases.
- Integer bitwise ops on negatives are two's complement in MSL
  (`-1 & 3 == 3`) — useful for branchless quadrant/selector logic.
- Avoid `half` (fp16) for anything precision-sensitive.

## Performance patterns

- **Shorten series with argument reduction.** Folding cos/sin arguments
  to [-π/4, π/4] — a modulo-2π reduction, then a quadrant fold
  `n = round(r·2/π)` with |n| ≤ 2 (an *exact* float scaling of the
  HALF_PI pair) and a branchless transform — cut the Horner series from
  16/15 to 9/9 coefficients (truncation ~2e-18, below the DF noise
  floor): 1.25× end-to-end. Rule: fold constants must scale exactly
  (small-integer multiplies only), and the fold error must stay below
  the noise floor it feeds.
- **Match the reference's iteration semantics verbatim before
  optimizing.** Whether the escape iteration is counted, cap values,
  rounding of coordinate mapping — each changes downstream pixels.
- Per-pixel/per-element independent kernels map perfectly onto Metal's
  threadgrid; threadgroup memory is rarely needed for that shape of
  work. Apple GPUs run independent work concurrently where possible.

## Concurrency: no MPS equivalent

NVIDIA's Multi-Process Service (a daemon aggregating several processes'
CUDA submissions into one GPU context, with partitioning/priority
controls) has **no Apple Metal equivalent**. On macOS each process gets
its own GPU context; the system multiplexes work without coordination,
partitioning, or priority controls. Measured on an M5 Pro: two
concurrent already-saturating renders gave a 1.01× wall-clock speedup —
nothing to aggregate. Implications:

- MPS-style co-tenancy only pays when each job is too small to saturate
  the GPU; then behavior is up to the scheduler, unmanaged.
- The reliable Apple pattern for many small replicas is **one process,
  many dispatches**: multiple `MTLCommandQueue`s, multithreaded command
  encoding (Metal is designed for it), or `MTLDispatchType.concurrent`
  compute passes. Shareable events exist for cross-device/process
  *synchronization*, not compute aggregation.
- Beware per-process driver quirks on Apple GPU paths (e.g. some
  OpenMM-on-Apple-OpenCL setups leak per kernel launch until process
  exit and must recycle contexts in child processes).

## Verification playbook (summary)

Full protocol in `references/verification.md`. Key steps:

1. A/B old vs new shader with the same binary.
2. Selftest with tolerances split into well-conditioned and extreme
   regimes — one mixed max-err column lets extreme vectors dominate and
   makes real accuracy look 3–4 orders of magnitude worse.
3. Dedicated function probe: dense sweep, exact boundaries, large
   magnitudes, specials (NaN/±inf/0).
4. Pixel diffs: byte-identical where rounding cannot change control
   flow; ~1–2% flips at chaotic boundaries are expected, not a bug.
5. Adjudicate exactly the flipped pixels against an independent
   reference (e.g. pure-Python doubles) to get the exact full-image
   match-rate delta without rerunning everything.
6. Ship if accuracy is neutral-to-better and it's faster; revert if the
   match rate drops meaningfully or any special-value semantics break.

## Benchmarking hygiene

- Measure at two or more resolutions and cross-check scaling: N× width
  ⇒ ~N²× time. A deviation means an outlier (GPU clock state, thermals)
  — rerun before quoting. (One 4000px run measured 107 s where 43 s was
  expected; the rerun confirmed the outlier.)
- For cross-language comparisons, report **iteration throughput
  (iters/s)**, not wall-clock per frame — it normalizes away differences
  in iteration-count distribution across pixels.
- Take repeats (×2 each) and quote the consistent pair, not single runs.
