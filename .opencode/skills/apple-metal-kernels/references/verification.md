# Verification playbook for shader/kernel changes

The full A/B verification protocol used for the power-tower fractal Metal
port. Each step exists because a shortcut once hid a real problem (or
would have).

## 1. A/B setup

- Save the pre-change shader (`git show HEAD:path/to/Shaders.metal`) and
  keep the new one in the tree.
- Same binary for both; add/uses a `--shaders <path>` override so the
  engine loads either revision at runtime. No recompiles between A and B.
- Pick comparison domains deliberately:
  - a domain where output must be **stable** (rounding changes cannot
    flip control flow) → expect byte-identical;
  - a domain known to be **chaotic** (tiny rounding changes flip
    iteration counts at boundaries) → flips expected.

## 2. Selftest

- Keep the in-binary selftest, but report error maxima in **two
  columns**: well-conditioned inputs (tight tolerance, e.g.
  `1e-11 + 2e-14·|x|`) and synthetic extreme vectors (|v| > 1e20 or
  0 < |v| < 1e-20, loose tolerance e.g. 1e-7).
- Why: a single max-err column is dominated by the extreme regime and
  makes well-conditioned accuracy look 3–4 orders of magnitude worse
  than it is (e.g. displayed 4.8e-09 where the real error is 5.8e-15).

## 3. Dedicated function probe

- A small standalone probe (compiled against each shader revision via
  the same runtime-compilation path, `mathMode = .safe`) that exercises
  the changed function directly:
  - dense uniform sweep over the argument domain → max error;
  - **exact boundaries** (multiples of π/4, fold points) → must be
    identical or better;
  - large magnitudes (the noisy range-reduction regime) → compare,
    don't expect improvement;
  - specials: NaN, ±inf, 0 → count semantic violations; must be 0.
- A probe result of "strictly more accurate, zero violations" is the
  strongest evidence a precision change is safe.

## 4. Pixel diffs

- Render both revisions on identical domains; diff the raw pixel buffers
  (a simple raw format — magic + dimensions + RGBA bytes — beats
  decoding PNGs).
- Byte-identical ⇒ strong pass.
- ~1–2% flipped pixels at chaotic boundaries ⇒ expected when series
  rounding changes; continue to adjudication. Quantify flip count and
  max channel delta.

## 5. Adjudication: exact full-image delta without a full rerun

When the two builds differ only on a small flipped set, evaluate **only
the flipped pixels** against an independent reference:

1. Write a slow but unambiguous reference of the iteration (pure Python
   with doubles; no shared code with the kernel).
2. Validate the reference on a sample of *non-flipped* pixels first —
   it should reproduce essentially all of them (confirms mapping,
   palette, and iteration semantics are ported correctly).
3. Run the reference on exactly the flipped pixels. Count:
   old-only correct, new-only correct, both, neither; plus mean L1
   distance to the reference per build.
4. Full-image exact-match delta = (new-only wins − old-only wins) /
   total pixels, added to the shared non-flipped match rate.

"Both = 0" is a structural consistency check: if the builds ever agree
with each other but disagree with the reference on the same pixel, the
adjudication logic is wrong.

## 6. Decision rule

- **Ship** if: probe accuracy neutral-to-better, zero special-value
  violations, flipped-pixel adjudication neutral-to-better, and faster.
- **Revert** if: full-image match rate drops meaningfully, or any
  NaN/inf/0 semantic violation appears, or output regresses on a
  stability domain.

## 7. Timing

- Table: workload × {old, new} × speedup, at ≥2 resolutions, ×2
  repeats each.
- Scaling cross-check: N× width ⇒ ~N²× time. If one number deviates,
  suspect an environmental outlier (GPU clock state) and rerun before
  quoting. (Observed: 107 s once, 43 s on rerun, matching both the 800px
  scaling and the historical figure.)
- Quote the consistent pair, never a single run.
