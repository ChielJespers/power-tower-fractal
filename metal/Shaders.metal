#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Double-float (DF) emulation library.
//
// MSL has no 64-bit float type, so deep-zoom precision is emulated with a
// double-float: a (hi, lo) pair of floats representing hi + lo with roughly
// 48 bits of effective mantissa (vs. 24 for plain float, 53 for CUDA double).
// Arithmetic follows the classic double-float construction (TwoSum, and a
// TwoProduct built on the hardware fused multiply-add — see df_two_prod);
// transcendentals are series-based with range reduction.
//
// Intentional divergences from the CUDA `double` originals (documented in
// metal/README.md):
//   - df_exp caps its argument: x > ln(1e15)  -> 1e15,  x < -87 -> 0.
//     This keeps DF finite; iteration counts still match CUDA because the
//     `powerRe > 700` escape check fires regardless of the capped value.
//   - cos/sin argument reduction is exact while |k*2pi| keeps ~48 bits
//     (|x| < ~1e13). Beyond that (and wherever the DF input itself carries
//     more than ~48 bits of magnitude) results are finite but chaotic noise,
//     exactly as they are for CUDA double at those magnitudes. A second wrap
//     stage guarantees the series never overflows for any finite input.
// ============================================================================

struct df { float hi; float lo; };

#define DEKKER      4097.0f
// TwoProduct via the hardware fused multiply-add (exact residual in one op;
// ~1.3x faster end-to-end than Dekker splitting, measured on Apple Silicon
// with bit-identical output). Set to 0 to fall back to Dekker splitting.
#define DF_TWO_PROD_FMA 1
#define SQRT_HALF   0.70710676908493042f
#define INV_TWO_PI  0.15915493667125702f
#define TWO_OVER_PI 0.63661977236758134f   // 2/pi; float rounding of the product
                                           // can only shift the quadrant choice
                                           // within ~1e-7 of a pi/4 boundary,
                                           // which the transform absorbs (see df_cis)
#define EXP_CAP_X   34.538776397705078f   // ln(1e15)
#define EXP_CAP_V   999999986991104.0f    // float(1e15)
#define EXP_MIN_X   -87.0f
#define POW700      700.0f

// ---- core constants ----
constant df LN2 = df{0.69314718246459961f, -1.9046542121259336e-09f};
constant df PI = df{3.1415927410125732f, -8.7422776573475858e-08f};
constant df HALF_PI = df{1.5707963705062866f, -4.3711388286737929e-08f};
constant df TWO_PI = df{6.2831854820251465f, -1.7484555314695172e-07f};
// ---- exp series coefficients: 1/n! for n=0..15 ----
constant df EXP_C0 = df{1.0f, 0.0f};
constant df EXP_C1 = df{1.0f, 0.0f};
constant df EXP_C2 = df{0.5f, 0.0f};
constant df EXP_C3 = df{0.1666666716337204f, -4.9670538793122887e-09f};
constant df EXP_C4 = df{0.041666667908430099f, -1.2417634698280722e-09f};
constant df EXP_C5 = df{0.0083333337679505348f, -4.3461720333759502e-10f};
constant df EXP_C6 = df{0.0013888889225199819f, -3.3631094437103215e-11f};
constant df EXP_C7 = df{0.00019841270113829523f, -2.7255968749334558e-12f};
constant df EXP_C8 = df{2.4801587642286904e-05f, -3.4069960936668198e-13f};
constant df EXP_C9 = df{2.7557318844628753e-06f, 3.7935712242972291e-14f};
constant df EXP_C10 = df{2.755731998149713e-07f, -7.5751122090511949e-15f};
constant df EXP_C11 = df{2.5052107943679403e-08f, 4.4176230446483665e-16f};
constant df EXP_C12 = df{2.0876755879584152e-09f, 1.1082839809204342e-16f};
constant df EXP_C13 = df{1.6059044372074283e-10f, -5.3525265115627256e-18f};
constant df EXP_C14 = df{1.147074536050896e-11f, 2.3722076892312381e-19f};
constant df EXP_C15 = df{7.6471636098127127e-13f, 1.2200710471178288e-20f};
// ---- cos series coefficients: (-1)^n/(2n)! for n=0..15 ----
constant df COS_C0 = df{1.0f, 0.0f};
constant df COS_C1 = df{-0.5f, 0.0f};
constant df COS_C2 = df{0.041666667908430099f, -1.2417634698280722e-09f};
constant df COS_C3 = df{-0.0013888889225199819f, 3.3631094437103215e-11f};
constant df COS_C4 = df{2.4801587642286904e-05f, -3.4069960936668198e-13f};
constant df COS_C5 = df{-2.755731998149713e-07f, 7.5751122090511949e-15f};
constant df COS_C6 = df{2.0876755879584152e-09f, 1.1082839809204342e-16f};
constant df COS_C7 = df{-1.147074536050896e-11f, -2.3722076892312381e-19f};
constant df COS_C8 = df{4.7794772561329454e-14f, 7.6254440444864298e-22f};
constant df COS_C9 = df{-1.5619206814541513e-16f, -1.5404471465941993e-24f};
constant df COS_C10 = df{4.110317590937049e-19f, 3.237511732860265e-27f};
constant df COS_C11 = df{-8.8967909595668481e-22f, -4.3288372034341836e-29f};
constant df COS_C12 = df{1.6117375912827668e-24f, -2.0186648406604e-32f};
constant df COS_C13 = df{-2.4795962847996784e-27f, 2.1574881543945071e-35f};
constant df COS_C14 = df{3.279889164105036e-30f, 7.2964803889477774e-38f};
constant df COS_C15 = df{-3.7699878092656533e-33f, 1.8044940714649967e-40f};
// ---- sin series coefficients: (-1)^n/(2n+1)! for n=0..14 ----
constant df SIN_C0 = df{1.0f, 0.0f};
constant df SIN_C1 = df{-0.1666666716337204f, 4.9670538793122887e-09f};
constant df SIN_C2 = df{0.0083333337679505348f, -4.3461720333759502e-10f};
constant df SIN_C3 = df{-0.00019841270113829523f, 2.7255968749334558e-12f};
constant df SIN_C4 = df{2.7557318844628753e-06f, 3.7935712242972291e-14f};
constant df SIN_C5 = df{-2.5052107943679403e-08f, -4.4176230446483665e-16f};
constant df SIN_C6 = df{1.6059044372074283e-10f, -5.3525265115627256e-18f};
constant df SIN_C7 = df{-7.6471636098127127e-13f, -1.2200710471178288e-20f};
constant df SIN_C8 = df{2.8114573589663704e-15f, -1.0462084739763658e-22f};
constant df SIN_C9 = df{-8.2206350784765214e-18f, -1.681478096855898e-25f};
constant df SIN_C10 = df{1.9572941524685808e-20f, -4.6129455138200169e-28f};
constant df SIN_C11 = df{-3.8681702979647308e-23f, 1.2733404317146773e-30f};
constant df SIN_C12 = df{6.4469503404791639e-26f, -5.6094691440285334e-34f};
constant df SIN_C13 = df{-9.1836898099573776e-29f, -5.383816950112988e-37f};
constant df SIN_C14 = df{1.13099624727078e-31f, 4.1373995769468457e-39f};
// ---- atan series coefficients: (-1)^k/(2k+1) for k=0..19 ----
constant df ATAN_C0 = df{1.0f, 0.0f};
constant df ATAN_C1 = df{-0.3333333432674408f, 9.9341077586245774e-09f};
constant df ATAN_C2 = df{0.20000000298023224f, -2.9802322831784522e-09f};
constant df ATAN_C3 = df{-0.1428571492433548f, 6.3862120036617398e-09f};
constant df ATAN_C4 = df{0.1111111119389534f, -8.2784229471499771e-10f};
constant df ATAN_C5 = df{-0.090909093618392944f, 2.7093021159885211e-09f};
constant df ATAN_C6 = df{0.076923079788684845f, -2.8656079731348427e-09f};
constant df ATAN_C7 = df{-0.066666670143604279f, 3.4769376267007601e-09f};
constant df ATAN_C8 = df{0.058823529630899429f, -2.1913472425527658e-10f};
constant df ATAN_C9 = df{-0.052631579339504242f, 3.9213582381236733e-10f};
constant df ATAN_C10 = df{0.0476190485060215f, -8.8697388322955817e-10f};
constant df ATAN_C11 = df{-0.043478261679410934f, 8.0984574601927761e-10f};
constant df ATAN_C12 = df{0.039999999105930328f, 8.9406965164684493e-10f};
constant df ATAN_C13 = df{-0.037037037312984467f, 2.759474315716659e-10f};
constant df ATAN_C14 = df{0.034482758492231369f, 1.284582856753147e-10f};
constant df ATAN_C15 = df{-0.032258063554763794f, -9.6136520966183525e-10f};
constant df ATAN_C16 = df{0.030303031206130981f, -9.0310070532950704e-10f};
constant df ATAN_C17 = df{-0.02857142873108387f, 1.5965530286710106e-10f};
constant df ATAN_C18 = df{0.027027027681469917f, -6.5444288877003487e-10f};
constant df ATAN_C19 = df{-0.025641025975346565f, 3.3432093204943669e-10f};

// ============================================================================
// Basic DF operations
// ============================================================================

df df_norm(df a) {
    float s = a.hi + a.lo;
    a.lo = a.lo - (s - a.hi);
    a.hi = s;
    return a;
}

// Exact splitting: s + err == a + b holds exactly (Knuth TwoSum).
df df_two_sum(float a, float b) {
    float s = a + b;
    float bb = s - a;
    float err = (a - (s - bb)) + (b - bb);
    return df{s, err};
}

df df_neg(df a) { return df{-a.hi, -a.lo}; }

df df_add(df a, df b) {
    df s = df_two_sum(a.hi, b.hi);
    s.lo += (a.lo + b.lo);
    return df_norm(s);
}

df df_sub(df a, df b) { return df_add(a, df_neg(b)); }

// Exact product splitting: err = a*b - fl(a*b), exactly. The hardware fused
// multiply-add keeps the full 48-bit product internally, so fma(a, b, -p)
// yields the residual in one operation instead of Dekker's ~10. Requires
// mathMode = .safe at compile time: the default "fast" mode reassociates
// float math and annihilates the error term (see main.swift). Bit-identical
// to Dekker splitting everywhere in normal range; DF_TWO_PROD_FMA 0 selects
// the fallback.
df df_two_prod(float a, float b) {
    float p = a * b;
#if DF_TWO_PROD_FMA
    return df{p, fma(a, b, -p)};
#else
    // Dekker; requires |a|, |b| < 2^96 or so to avoid overflow in the split
    // step (true for all values used here).
    float ah = a * DEKKER; ah = ah - (ah - a);
    float al = a - ah;
    float bh = b * DEKKER; bh = bh - (bh - b);
    float bl = b - bh;
    float err = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    return df{p, err};
#endif
}

df df_mul(df a, df b) {
    df p = df_two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return df_norm(p);
}

// Reciprocal via Newton-Raphson: r <- r * (2 - b*r).  The float-accurate
// start (~2^-24 relative) squares each iteration, so two iterations reach
// DF precision (~2^-48).
df df_recip(df b) {
    float r0 = 1.0f / b.hi;
    df r = df{r0, 0.0f};
    const df TWO = df{2.0f, 0.0f};
    for (int i = 0; i < 2; i++) {
        df br = df_mul(b, r);
        r = df_mul(r, df_sub(TWO, br));
    }
    return r;
}

df df_div(df a, df b) { return df_mul(a, df_recip(b)); }

df df_sqrt(df a) {
    if (a.hi != a.hi) return df{as_type<float>(0x7fc00000u), 0.0f};   // nan propagates
    if (!(a.hi > 0.0f)) return df{0.0f, 0.0f};   // 0 / negative -> 0 (callers guarantee a >= 0)
    float y0 = sqrt(a.hi);
    df y = df{y0, 0.0f};
    for (int i = 0; i < 3; i++) {
        df y2 = df_mul(y, y);
        df num = df_sub(a, y2);
        df den = df_add(y, y);
        y = df_add(y, df_div(num, den));
    }
    return y;
}

// true if z < 0 or z == -0 ( distinguishes signed zeros via reciprocal sign )
bool df_is_neg(df z) {
    if (z.hi < 0.0f) return true;
    if (z.hi > 0.0f) return false;
    if (z.lo < 0.0f) return true;
    if (z.lo > 0.0f) return false;
    return (1.0f / z.hi) < 0.0f;
}

bool df_gt(df a, df b) { return (a.hi > b.hi) || (a.hi == b.hi && a.lo > b.lo); }
bool df_lt(df a, df b) { return (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo); }
bool df_gt_c(df a, float c) { return (a.hi > c) || (a.hi == c && a.lo > 0.0f); }

// ============================================================================
// DF transcendentals
// ============================================================================

// log(x): frexp reduction to m in [sqrt(1/2), sqrt(2)), then
// ln(m) = 2*atanh((m-1)/(m+1)) with |t| <= 0.1716 (12-term series),
// plus e*ln2 and a second-order lo-part correction (u - u^2/2).
// log(0) = -inf, log(negative) = nan, log(nan) = nan (CUDA double semantics).
df df_log(df x) {
    const df ONE = df{1.0f, 0.0f};
    const df TWO = df{2.0f, 0.0f};
    if (x.hi != x.hi) return df{as_type<float>(0x7fc00000u), 0.0f};   // nan
    if (x.hi < 0.0f || (x.hi == 0.0f && x.lo < 0.0f)) {
        return df{as_type<float>(0x7fc00000u), 0.0f};          // nan
    }
    if (x.hi == 0.0f) {
        if (x.lo == 0.0f) {
            return df{as_type<float>(0xff800000u), 0.0f};       // -inf
        }
        x = df{x.lo, 0.0f};                                     // subnormal input: best effort
    }
    int e;
    float m = frexp(x.hi, e);
    df mm = df{m, 0.0f};
    if (m < SQRT_HALF) { mm = df{m * 2.0f, 0.0f}; e -= 1; }
    df t = df_div(df_sub(mm, ONE), df_add(mm, ONE));
    df u = df_mul(t, t);
    // atanh(t) = t * (C0 + u*(C1 + ... )) with positive coefficients 1/(2k+1);
    // ATAN_Ck carries (-1)^k, so odd k are negated. 12 terms: truncation
    // error <= t^25/25 ~ 3e-21 for |t| <= 0.1716.
    df p = df_neg(ATAN_C11);
    p = df_add(df_mul(p, u), ATAN_C10);
    p = df_add(df_mul(p, u), df_neg(ATAN_C9));
    p = df_add(df_mul(p, u), ATAN_C8);
    p = df_add(df_mul(p, u), df_neg(ATAN_C7));
    p = df_add(df_mul(p, u), ATAN_C6);
    p = df_add(df_mul(p, u), df_neg(ATAN_C5));
    p = df_add(df_mul(p, u), ATAN_C4);
    p = df_add(df_mul(p, u), df_neg(ATAN_C3));
    p = df_add(df_mul(p, u), ATAN_C2);
    p = df_add(df_mul(p, u), df_neg(ATAN_C1));
    p = df_add(df_mul(p, u), ATAN_C0);
    df result = df_mul(TWO, df_mul(p, t));
    result = df_add(result, df_mul(df{(float)e, 0.0f}, LN2));
    // log(x.hi + x.lo) = log(x.hi) + u - u^2/2 + O(u^3), u = x.lo/x.hi ~ 2^-24;
    // the cubic residual (~7e-23) is far below the DF ulp.
    df ul = df_div(df{x.lo, 0.0f}, df{x.hi, 0.0f});
    df corr = df_sub(ul, df_mul(df{0.5f, 0.0f}, df_mul(ul, ul)));
    result = df_add(result, corr);
    return result;
}

// exp(x): k = round(x/ln2) reduction, r = x - k*ln2 in [-ln2/2, ln2/2],
// 16-term Taylor series for e^r, exact 2^k scaling via exponent bits.
// Capped arguments (see header comment).
df df_exp(df x) {
    if (x.hi > EXP_CAP_X) return df{EXP_CAP_V, 0.0f};
    if (x.hi < EXP_MIN_X) return df{0.0f, 0.0f};
    df q = df_div(x, LN2);
    float kf = floor(q.hi + q.lo + 0.5f);   // round-to-nearest using the 48-bit quotient
    long k = (long)kf;
    if (k < -126) k = -126;
    if (k > 127) k = 127;
    df r = df_sub(x, df_mul(df{(float)k, 0.0f}, LN2));
    df p = EXP_C15;
    p = df_add(df_mul(p, r), EXP_C14);
    p = df_add(df_mul(p, r), EXP_C13);
    p = df_add(df_mul(p, r), EXP_C12);
    p = df_add(df_mul(p, r), EXP_C11);
    p = df_add(df_mul(p, r), EXP_C10);
    p = df_add(df_mul(p, r), EXP_C9);
    p = df_add(df_mul(p, r), EXP_C8);
    p = df_add(df_mul(p, r), EXP_C7);
    p = df_add(df_mul(p, r), EXP_C6);
    p = df_add(df_mul(p, r), EXP_C5);
    p = df_add(df_mul(p, r), EXP_C4);
    p = df_add(df_mul(p, r), EXP_C3);
    p = df_add(df_mul(p, r), EXP_C2);
    p = df_add(df_mul(p, r), EXP_C1);
    p = df_add(df_mul(p, r), EXP_C0);
    float scale = as_type<float>(uint(k + 127) << 23);
    return df_mul(p, df{scale, 0.0f});
}

// Reduce x modulo 2*pi to r in [-pi, pi].
//
// Sign-symmetric: |x| is reduced with k = round(|x|/2pi) >= 0, so all chunk
// products are positive and add monotonically -- two's-complement chunks for
// negative k would instead cancel ~2^48-scale terms and destroy the result.
// k is split into 24-bit chunks so k*2pi is computed exactly in DF for any k
// that fits in a signed 64-bit integer (|x| < ~2.9e19).
//
// A second wrap stage guarantees |r| <= ~pi even when the first stage lost DF
// precision at huge |x| (noisy regime: the input itself carries only ~48
// significant bits there, so the true residue is unknowable -- any wrapped
// value keeps the cos/sin series finite, matching CUDA double's noisy regime).
// NaN in, NaN out.
df df_reduce_2pi(df x) {
    if (x.hi != x.hi) return x;
    bool neg = (x.hi < 0.0f) || (x.hi == 0.0f && x.lo < 0.0f);
    df ax = neg ? df_neg(x) : x;
    float q = ax.hi * INV_TWO_PI;
    if (q != q) return x;                        // +-inf input -> nan residue
    if (q > 4.6e18f) q = 4.6e18f;
    long k = (long)floor(q + 0.5f);
    long c1 = (k >> 24) & 0xFFFFFF;
    long c0 = k & 0xFFFFFF;
    df kp = df_mul(df{(float)c0, 0.0f}, TWO_PI);
    df part = df_mul(df{(float)c1, 0.0f}, TWO_PI);
    kp = df_add(kp, df_mul(part, df{16777216.0f, 0.0f}));          // * 2^24 (exact)
    long c2 = k >> 48;                       // nonzero only for |x| > 2.9e19
    if (c2 != 0) {
        part = df_mul(df{(float)c2, 0.0f}, TWO_PI);
        kp = df_add(kp, df_mul(part, df{281474976710656.0f, 0.0f})); // * 2^48 (exact)
    }
    df r = df_sub(ax, kp);
    // Second wrap: re-wrap in DF while the residual is modest; beyond 1e15 the
    // residue is pure noise, so wrap coarsely in float (frac == 0 there, giving
    // a deterministic -pi) instead of risking (long) overflow.
    if (r.hi > 4.0f || r.hi < -4.0f) {
        if (r.hi > 1e15f || r.hi < -1e15f) {
            float q2 = r.hi * INV_TWO_PI;
            float frac = q2 - floor(q2);
            r = df{(frac - 0.5f) * 6.2831855f, 0.0f};
        } else {
            float q2 = r.hi * INV_TWO_PI;
            long k2 = (long)floor(q2 + 0.5f);
            r = df_sub(r, df_mul(df{(float)k2, 0.0f}, TWO_PI));
        }
    }
    return neg ? df_neg(r) : r;
}

struct cis { df c; df s; };

// (cos x, sin x) sharing one argument reduction, in two stages.
//
// Stage 1 reduces modulo 2*pi (df_reduce_2pi: chunked exact products, second
// wrap, NaN / noisy-regime semantics), leaving r0 in [-pi, pi]. Stage 2 folds
// to a quadrant: n = round(r0 * 2/pi) in {-2..2}, r = r0 - n*(pi/2) in
// [-pi/4, pi/4], and the quadrant transform is applied branchlessly
// (k = n mod 4, odd k swaps cos/sin):
//   k=0: ( cos r,  sin r)   k=1: (-sin r, cos r)
//   k=2: (-cos r, -sin r)   k=3: ( sin r, -cos r)
//
// n*(pi/2) is an exact float scaling of the HALF_PI pair (|n| <= 2), so the
// only fold error is HALF_PI's ~48-bit representation of pi/2: <= ~6e-15
// absolute -- five orders below the 2*pi reduction's own error at moderate
// |x| and far below the cos/sin selftest tolerance. A mischosen n near a
// pi/4 boundary (float rounding of q) only overshoots |r| by ~1e-7; the
// transform identity holds for whichever n was used, and the series
// truncation is unchanged at that scale.
//
// Series valid for |r| <= pi/4 (+eps): cos to r^16/16! (truncation ~2e-18),
// sin to r^17/17! (~8e-20) -- both below the ~48-bit DF noise floor.
cis df_cis(df x) {
    df r0 = df_reduce_2pi(x);
    if (r0.hi != r0.hi) return cis{r0, r0};            // NaN in, NaN out
    float q = r0.hi * TWO_OVER_PI;                     // |q| <= 2 + eps
    long n = (long)floor(q + 0.5f);                    // in {-2..2}
    df r = df_sub(r0, df{(float)n * HALF_PI.hi, (float)n * HALF_PI.lo});
    df r2 = df_mul(r, r);
    df pc = COS_C8;
    pc = df_add(df_mul(pc, r2), COS_C7);
    pc = df_add(df_mul(pc, r2), COS_C6);
    pc = df_add(df_mul(pc, r2), COS_C5);
    pc = df_add(df_mul(pc, r2), COS_C4);
    pc = df_add(df_mul(pc, r2), COS_C3);
    pc = df_add(df_mul(pc, r2), COS_C2);
    pc = df_add(df_mul(pc, r2), COS_C1);
    pc = df_add(df_mul(pc, r2), COS_C0);
    df ps = SIN_C8;
    ps = df_add(df_mul(ps, r2), SIN_C7);
    ps = df_add(df_mul(ps, r2), SIN_C6);
    ps = df_add(df_mul(ps, r2), SIN_C5);
    ps = df_add(df_mul(ps, r2), SIN_C4);
    ps = df_add(df_mul(ps, r2), SIN_C3);
    ps = df_add(df_mul(ps, r2), SIN_C2);
    ps = df_add(df_mul(ps, r2), SIN_C1);
    ps = df_add(df_mul(ps, r2), SIN_C0);
    df sv = df_mul(r, ps);                             // sin r = r * ps(r)
    long k = n & 3;                                    // two's complement: -2 -> 2, -1 -> 3
    df c = (k & 1) ? sv : pc;
    df s = (k & 1) ? pc : sv;
    float m1 = (((k >> 1) ^ k) & 1) ? -1.0f : 1.0f;    // negate cos for k in {1, 2}
    float m2 = ((k >> 1) & 1) ? -1.0f : 1.0f;          // negate sin for k in {2, 3}
    c.hi *= m1; c.lo *= m1;
    s.hi *= m2; s.lo *= m2;
    return cis{c, s};
}

// atan(q): reciprocal reduction for |q| > 1 (atan(q) = sign(q)*pi/2 - atan(1/q)),
// then the halving formula t = q/(1+sqrt(1+q^2)) in [-tan(pi/8), tan(pi/8)]
// with atan(q) = 2*atan(t); 20-term alternating series (truncation ~1e-17).
df df_atan(df q) {
    const df ONE = df{1.0f, 0.0f};
    const df TWO = df{2.0f, 0.0f};
    df off = df{0.0f, 0.0f};
    if (q.hi != q.hi) return q;                                   // nan in, nan out
    if (q.hi > 1e19f) return HALF_PI;                              // atan(+inf) = pi/2
    if (q.hi < -1e19f) return df_neg(HALF_PI);                     // atan(-inf) = -pi/2
    bool recip = (q.hi > 1.0f || q.hi < -1.0f);
    if (recip) {
        off = (q.hi < 0.0f) ? df_neg(HALF_PI) : HALF_PI;
        q = df_div(ONE, q);
    }
    df q2 = df_mul(q, q);
    df sq = df_sqrt(df_add(ONE, q2));
    df t = df_div(q, df_add(ONE, sq));
    df u = df_mul(t, t);
    df p = ATAN_C19;
    p = df_add(df_mul(p, u), ATAN_C18);
    p = df_add(df_mul(p, u), ATAN_C17);
    p = df_add(df_mul(p, u), ATAN_C16);
    p = df_add(df_mul(p, u), ATAN_C15);
    p = df_add(df_mul(p, u), ATAN_C14);
    p = df_add(df_mul(p, u), ATAN_C13);
    p = df_add(df_mul(p, u), ATAN_C12);
    p = df_add(df_mul(p, u), ATAN_C11);
    p = df_add(df_mul(p, u), ATAN_C10);
    p = df_add(df_mul(p, u), ATAN_C9);
    p = df_add(df_mul(p, u), ATAN_C8);
    p = df_add(df_mul(p, u), ATAN_C7);
    p = df_add(df_mul(p, u), ATAN_C6);
    p = df_add(df_mul(p, u), ATAN_C5);
    p = df_add(df_mul(p, u), ATAN_C4);
    p = df_add(df_mul(p, u), ATAN_C3);
    p = df_add(df_mul(p, u), ATAN_C2);
    p = df_add(df_mul(p, u), ATAN_C1);
    p = df_add(df_mul(p, u), ATAN_C0);
    df a = df_mul(TWO, df_mul(p, t));
    return recip ? df_sub(off, a) : df_add(a, off);
}

// atan2 with C99 quadrant semantics (including signed zeros:
// atan2(+0, x<0) = +pi, atan2(-0, x<0) = -pi, atan2(+-0, +-0) = +-0).
df df_atan2(df y, df x) {
    if (x.hi != x.hi || y.hi != y.hi) {
        return df{as_type<float>(0x7fc00000u), 0.0f};              // nan
    }
    bool xpos = (x.hi > 0.0f) || (x.hi == 0.0f && x.lo > 0.0f);
    bool xneg = (x.hi < 0.0f) || (x.hi == 0.0f && x.lo < 0.0f);
    if (xpos) return df_atan(df_div(y, x));
    if (xneg) {
        df a = df_atan(df_div(y, x));
        // y > 0 or +0 -> +pi side; y < 0 or -0 -> -pi side
        bool yNonNeg = (y.hi > 0.0f) || (y.hi == 0.0f && y.lo > 0.0f) ||
                       (y.hi == 0.0f && y.lo == 0.0f && !df_is_neg(y));
        return yNonNeg ? df_add(a, PI) : df_sub(a, PI);
    }
    // x == 0 (either zero sign)
    bool yzero = (y.hi == 0.0f && y.lo == 0.0f);
    if (yzero) return df{0.0f, 0.0f};
    return df_is_neg(y) ? df_neg(HALF_PI) : HALF_PI;
}

// ============================================================================
// Render parameters (mirrored by Params in main.swift — keep field order and
// types identical so the Swift and MSL layouts agree).
// ============================================================================

struct Params {
    df reStart, reEnd, imStart, imEnd, convRadius;
    int n, H, W, maxIter, tOffset;
    // Deep-zoom fields: the domain center and epsilon (real half-range; the
    // imaginary half-range is identical) as exact 256-bit fixed-point values
    // (8 x uint32, LSB first, 128 fractional bits), parsed from decimal
    // strings on the host. Ignored by every non-deep kernel.
    uint centerRe[8];
    uint centerIm[8];
    uint epsRe[8];
};

// Pixel coordinate mapping, faithful to the CUDA kernels (including their
// x = T % H indexing, which only matters for non-square domains).
df pixel_re(constant Params& p, int x, int y) {
    return df_add(p.reStart,
                  df_mul(df_div(df{(float)x, 0.0f}, df{(float)p.W, 0.0f}),
                         df_sub(p.reEnd, p.reStart)));
}

df pixel_im(constant Params& p, int x, int y) {
    return df_sub(p.imEnd,
                  df_mul(df_div(df{(float)y, 0.0f}, df{(float)p.H, 0.0f}),
                         df_sub(p.imEnd, p.imStart)));
}

// ============================================================================
// Palette mode (main.cu / linzoom.cu): output = shade 0..255.
// shade = (255*iters)/maxIter. The host maps shade 255 (iters == maxIter)
// to black and shades 0..254 through the HSV palette.
// Note: CUDA's `if (re == 0 && im == 0) color[T] = black;` is dead code —
// the unconditional final assignment overwrites it, so an exact (0,0) pixel
// actually receives palette[0] (red). Replicated here as shade 0.
//
// Convergence shortcut (both palette kernels): any pixel that never trips
// the escape test runs to maxIter and emits shade 255 (black), so a pixel
// that is *provably* unable to escape may stop early and emit 255 directly
// — byte-identical output, large speedup on interior-heavy views. The test,
// run every 16 passes (~9 extra DF ops amortized to <1% on chaotic views),
// after pass n has produced w_n:
//   step  = |w_n - w_{n-1}|,  step^2 < convRadius^2       (orbit nearly still)
//   P̃    = Re(w_n * Log c)
//   pmax = P̃ + 9*step*|Log c|                            (max Re(z*Log c)
//          over the disk disk(w_n, 9*step), since Re(z*Log c) is linear)
//   bound = |Log c| * exp(pmax)                           (sup |f'| on disk)
//   bound < 0.9  =>  trapped.
// Why that is airtight: f(z) = exp(z*Log c) has f'(z) = Log c * exp(z*Log c),
// so sup |f'| over disk(w_n, 9*step) is exactly bound < 0.9. The segment
// [w_{n-1}, w_n} lies inside that disk, hence |w_{n+1} - w_n| <= bound*step,
// and inductively |w_{n+k} - w_n| <= step*(bound + bound^2 + ...) <=
// 9*step*(bound/0.9) <= 9*step: the whole future orbit stays in
// disk(w_n, 9*step), where every exponent satisfies powerRe <= pmax. From
// bound < 0.9, pmax < ln(0.9/|Log c|) < 700 for any representable |Log c|
// (df_exp's 1e15 cap closes the last sliver: a capped df_exp makes
// bound >= |Log c|*1e15, which stays < 0.9 only for |Log c| < 9e-16, and
// then pmax <= |w|*|Log c| + 9*step*|Log c| <= 0.9 + tiny anyway) — far
// below the 700 escape threshold, so the orbit can never escape: the
// unmodified kernel would run it to maxIter and emit 255. Rounding drift is
// bounded by ~10*(bound/(1-bound))*eps*|w| <= 90*eps*(|w|*|Log c|) <=
// 90*eps*0.9 ~ 6e-12 (DF) / 5e-6 (float) — negligible against the radius
// and the 700 margin. The capped df_exp only ever *increases* bound,
// keeping the test conservative. NaN inputs fail every comparison,
// disabling the shortcut.
//
// Cycle detection (DF palette kernel only): a period-p orbit (p = 2..8) is
// trapped the same way. Every 16 passes, a 9-slot threadgroup ring of the
// last orbit points supplies the smallest p with
//   d_p^2 = |w_n - w_{n-p}|^2 < convRadius^2.
// Then a disk-invariance proof shows the orbit can never escape. Let
//   r_0 = max(4*d_p, floor),  D_0 = disk(w_n, r_0)     (floor 1e-9)
// and propagate disks D_i = disk(c_i, r_i) for i = 1..p, where the center
// c_i = f^i(w_n) is iterated with the *same ops as the main loop* (so
// c_p == w_{n+p} bitwise) and the radius follows the mean-value inequality
//   r_i = r_{i-1} * sup|f'| over disk(c_{i-1}, r_{i-1}) * (1 + 1e-6) + slack,
//   sup|f'| = |Log c| * exp(pm_{i-1}),  pm = sup Re(z*Log c) on the disk
//          = Re(c_{i-1}*Log c) + r_{i-1}*|Log c|   (linear, so exact)
//   slack  = 1e-12*(1+|c_{i-1}|).
// Hence f^i(D_0) ⊆ D_i for all i. If containment holds,
//   |c_p - c_0| + r_p <= r_0,
// then f^p(D_0) ⊆ D_0: D_0 is forward-invariant, so the orbit starting at
// w_n ∈ D_0 never leaves it. No-escape: every future point w_{n+k},
// k = m*p + j, lies in f^j(D_0) ⊆ D_j, where powerRe <= pm_j; the proof
// rejects (trapped = false) as soon as pm_j >= EXP_CAP_X, so on acceptance
// every orbit point satisfies powerRe <= 34.54 << 700: toggleOverflow never
// fires and the unmodified kernel would run the pixel to maxIter → 255.
// The EXP_CAP_X reject also keeps df_exp in its exact (uncapped) regime, so
// sup|f'| is sound (a capped exp would *underestimate* M and break the
// radius bound), and it prevents exp overflow. Underflow (exp → 0) leaves
// r_i = slack; the true spread there is < r*|Log c|*1e-38, which exceeds
// slack only for r > 3e25 — but then the *previous* pm already satisfied
// pm >= r*|Log c| - |c|*|Log c| with |c| <= e^34.54 = 1e15, so pm >
// EXP_CAP_X and the step was rejected first. The containment comparison and
// the pm test are written NaN-closed: any NaN fails the proof, disabling the
// shortcut.
//
// The F kernel deliberately keeps no cycle detection: either history scheme
// (18KB/threadgroup ring, or 16 loop-carried registers) costs it ~30% —
// the float kernel is register/issue-bound, so history management and the
// scan dominate — while only ~24% of its bounded pixels ever trap, a net
// loss. The DF kernel, by contrast, is exp-bound, and cycle detection wins
// 1.6x on cycle-heavy views.
//
// Retry gate: weakly attracting cycles (|mu| ~ 0.999) satisfy d_p^2 <
// convRadius^2 long before they are lock-tight, and their containment
// structurally fails at every attempt (the slack term keeps r_p >
// r_0 - d_p). Re-attempting every 16 passes would waste ~5% on bounded
// views, so a failed proof records gate16 = d_p^2/16 and the pixel only
// re-attempts once d_p^2 < gate16 — d_p^2 then shrinks geometrically, so
// attempts are geometrically sparse (once per ~16x closer), while strongly
// attracting cycles pass on the first attempt.
// ============================================================================

kernel void fillColorPaletteDF(device int* color [[buffer(0)]],
                               constant Params& p [[buffer(1)]],
                               uint tid [[thread_position_in_grid]],
                               uint tgid [[thread_position_in_threadgroup]]) {
    uint T = tid + uint(p.tOffset);
    if (T >= uint(p.n)) return;
    int x = int(T) % p.H;
    int y = int(T) / p.H;
    df re = pixel_re(p, x, y);
    df im = pixel_im(p, x, y);

    int iters = 0;
    int shade;
    if (re.hi == 0.0f && re.lo == 0.0f && im.hi == 0.0f && im.lo == 0.0f) {
        shade = 0;                                       // CUDA dead-code quirk: palette[0] (red)
    } else {
        df logRe = df_mul(df{0.5f, 0.0f},
                          df_log(df_add(df_mul(re, re), df_mul(im, im))));
        df logIm = df_atan2(im, re);
        df cr = p.convRadius;
        df cr2 = df_mul(cr, cr);                                     // step^2 filter
        df lc2 = df_add(df_mul(logRe, logRe), df_mul(logIm, logIm)); // |Log c|^2
        df nextRe = re, nextIm = im;
        bool toggleOverflow = false;
        // Cycle-detection state (see block comment above): a 9-slot ring of
        // the last orbit points (9 slots, not 8, so w_{n-8} survives next
        // to w_n and periods 2..8 are all reachable), plus a retry gate
        // holding d_p^2/16 of the last failed candidate. The ring lives in
        // threadgroup memory, strided by tgid: 36 floats per thread (9 slots
        // x df x (re, im)); 64 threads matches the host's DF threadgroup.
        threadgroup float ring[64 * 36];
        uint rbase = tgid * 36;
        uint slot = 0;
        df gate16 = df{1e28f, 0.0f};        // >> any cr2: first attempt free
        while (iters < p.maxIter && !toggleOverflow) {
            df curRe = nextRe, curIm = nextIm;                       // w_{n-1}
            df powerRe = df_sub(df_mul(curRe, logRe), df_mul(curIm, logIm));
            df powerIm = df_add(df_mul(curRe, logIm), df_mul(curIm, logRe));
            if (df_gt_c(powerRe, POW700)) toggleOverflow = true;
            cis cs = df_cis(powerIm);
            df e = df_exp(powerRe);
            nextRe = df_mul(e, cs.c);
            nextIm = df_mul(e, cs.s);
            iters += 1;
            slot += 1; if (slot == 9) slot = 0;          // slot = iters % 9
            ring[rbase + slot * 4]     = nextRe.hi;
            ring[rbase + slot * 4 + 1] = nextRe.lo;
            ring[rbase + slot * 4 + 2] = nextIm.hi;
            ring[rbase + slot * 4 + 3] = nextIm.lo;
            // Convergence shortcut (see block comment above): every 16
            // passes, test whether the orbit is trapped near a fixed point.
            if ((iters & 15) == 0 && !toggleOverflow) {
                df dRe = df_sub(nextRe, curRe);
                df dIm = df_sub(nextIm, curIm);
                df step2 = df_add(df_mul(dRe, dRe), df_mul(dIm, dIm));
                if (df_lt(step2, cr2)) {
                    df pTilde = df_sub(df_mul(nextRe, logRe), df_mul(nextIm, logIm));
                    df lmag = df_sqrt(lc2);
                    df step = df_sqrt(step2);
                    df pmax = df_add(pTilde, df_mul(df{9.0f, 0.0f}, step));
                    df bound = df_mul(lmag, df_exp(pmax));
                    if (df_lt(bound, df{0.9f, 0.0f})) {
                        color[tid] = 255;    // trapped: provably runs to maxIter
                        return;
                    }
                }
                // Cycle detection (see block comment above): smallest period
                // p in 2..8 with |w_n - w_{n-p}|^2 < convRadius^2, then a
                // disk-invariance proof that the orbit can never escape.
                int cp = 0;
                df dp2 = df{0.0f, 0.0f};
                for (int q = 2; q <= 8; q++) {
                    uint s = slot + 9u - uint(q);
                    if (s >= 9u) s -= 9u;                 // slot of w_{n-q}
                    df orr = df{ring[rbase + s * 4], ring[rbase + s * 4 + 1]};
                    df oim = df{ring[rbase + s * 4 + 2], ring[rbase + s * 4 + 3]};
                    df dr = df_sub(nextRe, orr);
                    df di = df_sub(nextIm, oim);
                    df d2 = df_add(df_mul(dr, dr), df_mul(di, di));
                    if (df_lt(d2, cr2)) {
                        cp = q; dp2 = d2;
                        break;
                    }
                }
                // Retry gate: after a failed proof, only re-attempt once
                // d_p^2 has dropped 16x below the failed value, so weakly
                // attracting cycles are tried rarely instead of every check.
                if (cp > 0 && df_lt(dp2, gate16)) {
                    df lmag = df_sqrt(lc2);
                    df four = df_mul(df{4.0f, 0.0f}, df_sqrt(dp2));
                    df r = four;                          // r_0 = max(4*d_p, floor)
                    if (df_lt(four, df{1e-9f, 0.0f})) r = df{1e-9f, 0.0f};
                    df cRe = nextRe, cIm = nextIm;        // c_0 = w_n
                    df rp = r;
                    bool trapped = true;
                    for (int j = 1; j <= cp; j++) {
                        // pm = sup Re(z*Log c) over disk(c_{j-1}, rp). The
                        // reject at EXP_CAP_X keeps df_exp in its exact
                        // (uncapped) regime, so M below is a sound sup|f'|
                        // bound, and it doubles as the no-escape guard
                        // (34.5 << 700 >> any rounding drift).
                        df pm = df_add(df_sub(df_mul(cRe, logRe), df_mul(cIm, logIm)),
                                       df_mul(rp, lmag));
                        if (!df_lt(pm, df{EXP_CAP_X, 0.0f})) { trapped = false; break; }
                        // Advance the center one exact orbit step (same ops
                        // as the main loop, so c_j == w_{n+j} bitwise).
                        df pRe = df_sub(df_mul(cRe, logRe), df_mul(cIm, logIm));
                        df pIm = df_add(df_mul(cRe, logIm), df_mul(cIm, logRe));
                        cis cs2 = df_cis(pIm);
                        df ep = df_exp(pRe);
                        df nRe = df_mul(ep, cs2.c);
                        df nIm = df_mul(ep, cs2.s);
                        // Radius bound: r_j = r_{j-1} * sup|f'| * (1+1e-6)
                        // + 1e-12*(1+|c_{j-1}|) slack for rounding drift.
                        df M = df_mul(lmag, df_exp(pm));
                        df wmag = df_sqrt(df_add(df_mul(cRe, cRe), df_mul(cIm, cIm)));
                        df slack = df_mul(df{1e-12f, 0.0f},
                                          df_add(wmag, df{1.0f, 0.0f}));
                        rp = df_add(df_mul(df_mul(rp, M), df{1.000001f, 0.0f}), slack);
                        cRe = nRe; cIm = nIm;
                    }
                    if (trapped) {
                        // Containment: |c_p - c_0| + r_p <= r_0 makes
                        // f^p(D_0) a subset of D_0, so the orbit never
                        // leaves D_0 and never escapes (all its points sit
                        // in some disk(c_j, r_j) with powerRe <= pm_j <=
                        // EXP_CAP_X = 34.5 << 700).
                        df dcr = df_sub(cRe, nextRe);
                        df dci = df_sub(cIm, nextIm);
                        df dcl = df_sqrt(df_add(df_mul(dcr, dcr), df_mul(dci, dci)));
                        if (df_lt(df_add(dcl, rp), r)) {
                            color[tid] = 255;    // cycle-trapped: runs to maxIter
                            return;
                        }
                    }
                    gate16 = df_mul(dp2, df{0.0625f, 0.0f});   // throttle retries
                }
            }
        }
        shade = (255 * iters) / p.maxIter;
    }
    // color[] is chunk-local: the host allocates one buffer per chunk and
    // reads back [0, count), so index by tid, not by the absolute T.
    color[tid] = shade;
}

float fexp_cap(float x) {
    if (x > EXP_CAP_X) return EXP_CAP_V;
    if (x < EXP_MIN_X) return 0.0f;
    return exp(x);
}

kernel void fillColorPaletteF(device int* color [[buffer(0)]],
                              constant Params& p [[buffer(1)]],
                              uint tid [[thread_position_in_grid]]) {
    uint T = tid + uint(p.tOffset);
    if (T >= uint(p.n)) return;
    int x = int(T) % p.H;
    int y = int(T) / p.H;
    float re = p.reStart.hi + ((float)x / (float)p.W) * (p.reEnd.hi - p.reStart.hi);
    float im = p.imEnd.hi - ((float)y / (float)p.H) * (p.imEnd.hi - p.imStart.hi);

    int iters = 0;
    int shade;
    if (re == 0.0f && im == 0.0f) {
        shade = 0;                                       // CUDA dead-code quirk: palette[0] (red)
    } else {
        float logRe = 0.5f * log(re * re + im * im);
        float logIm = atan2(im, re);
        float cr2 = p.convRadius.hi * p.convRadius.hi;               // step^2 filter
        float lc2 = logRe * logRe + logIm * logIm;                   // |Log c|^2
        float nextRe = re, nextIm = im;
        bool toggleOverflow = false;
        while (iters < p.maxIter && !toggleOverflow) {
            float curRe = nextRe, curIm = nextIm;                    // w_{n-1}
            float powerRe = curRe * logRe - curIm * logIm;
            float powerIm = curRe * logIm + curIm * logRe;
            if (powerRe > POW700) toggleOverflow = true;
            float e = fexp_cap(powerRe);
            float c = cos(powerIm);
            float s = sin(powerIm);
            nextRe = e * c;
            nextIm = e * s;
            iters += 1;
            // Convergence shortcut (see the palette-mode block comment):
            // every 16 passes, test whether the orbit is trapped near a
            // fixed point. Same proof as the DF kernel; float rounding drift
            // (~5e-6 at bound < 0.9) is still negligible against the 700
            // escape threshold.
            if ((iters & 15) == 0 && !toggleOverflow) {
                float dRe = nextRe - curRe, dIm = nextIm - curIm;
                float step2 = dRe * dRe + dIm * dIm;
                if (step2 < cr2) {
                    float pTilde = nextRe * logRe - nextIm * logIm;
                    float lmag = sqrt(lc2);
                    float step = sqrt(step2);
                    float pmax = pTilde + 9.0f * step * lmag;
                    float bound = lmag * fexp_cap(pmax);
                    if (bound < 0.9f) {
                        color[tid] = 255;    // trapped: provably runs to maxIter
                        return;
                    }
                }
            }
        }
        shade = (255 * iters) / p.maxIter;
    }
    // color[] is chunk-local: the host allocates one buffer per chunk and
    // reads back [0, count), so index by tid, not by the absolute T.
    color[tid] = shade;
}

// ============================================================================
// Perturbation mode (opt-in via --perturb, DF palette path only):
// float32 delta iteration against a high-precision reference orbit.
//
// The reference orbit W_n is the double-float iteration of the pixel at the
// domain center, computed once per frame by `refOrbit` with the exact same
// DF ops as fillColorPaletteDF (so W_n is bit-identical to that pixel's
// baseline orbit). Each pixel then iterates its *delta* to the reference in
// plain float32. With w_n = W_n + delta_n and Log c = L_ref + dL (c = the
// pixel's own base), the iteration w_{n+1} = exp(w_n * Log c) rewrites
// EXACTLY (no linearization) as
//     eps_k   = W_k * dL + delta_k * L
//     delta_{k+1} = W_{k+1} * (exp(eps_k) - 1)
// because w_{n+1} = exp(W_k*L_ref + eps_k) = W_{k+1} * exp(eps_k). The
// cancellations L - L_ref and c - W_0 are evaluated in DF once per pixel
// (df_sub is exact across the cancellation) and rounded to float a single
// time; after that the whole loop is float32, ~10x cheaper per pass than a
// DF pass. exp(eps) - 1 uses a 5th-order series for |eps|^2 < 1/16
// (truncation <= 0.25^6/720 ~ 4e-7, i.e. float precision) and the direct
// exp/cos/sin form otherwise.
//
// Correctness (byte-identical output vs fillColorPaletteDF):
//  - Handoff: the float loop bails to the verbatim DF loop (below) when
//    |delta|^2 > PERT_DELTA_MAX^2 or the approximate escape quantity
//    pre_k = prref_k + Re(eps_k) approaches 700 (within PERT_MARGIN). The
//    DF loop reproduces the baseline iteration exactly, so every handed-off
//    pixel is bit-identical by construction. NaN anywhere trips the
//    handoff (the tests are written as negated <=, so NaN fails them).
//  - Completion: a pixel that finishes all maxIter passes with
//    |delta_k|^2 <= PERT_DELTA_MAX^2 and pre_k <= 700 - PERT_MARGIN for
//    every k never escapes, so the baseline would run it to maxIter and
//    emit shade 255 — this kernel emits 255 directly. Bound: for every k,
//    true powerRe_k = Re(w_k * L) = prref_k + Re(W_k*dL) + Re(delta_true,k * L)
//    <= [pre_k + float-error] + |delta_true,k| * |L| where delta_true,k =
//    delta_k + E_k (E_k = accumulated float drift). With prref_k <= 700 - 1,
//    |delta| <= 0.25 and |L| ~ 4, powerRe_k <= 699 + 1.01 + 4*E_k < 700 for
//    any drift E_k < 0.24 — float drift over 10^4 passes is ~1e-7 per pass
//    times the orbit's (moderate, bounded-orbit) sensitivity, orders of
//    magnitude below that. The reference orbit itself is bounded while
//    valid (df_exp's 1e15 cap keeps |W_n| finite; prref_n <= 700 by the
//    validity check), which is what makes the bound work.
//  - The reference pixel itself has delta == 0 identically and completes to
//    255, matching its baseline orbit (bounded because the reference is
//    valid). A (0,0) pixel takes the same shade-0 quirk branch as baseline.
//
// Perturbation is only engaged for narrow domains (host-side guard: both
// ranges <= 0.5, so |delta_0| stays within a handoff or two of the frame
// edges) and falls back to the plain DF kernel when the reference orbit
// itself escapes or is degenerate.
// ============================================================================

#define PERT_DELTA_MAX 0.25f
#define PERT_MARGIN    1.0f

// Single-threaded: computes the reference orbit W_0..W_maxIter into
// orb[2+2k], orb[3+2k] (df pairs), with orb[0], orb[1] = L_ref = Log c_ref.
// prref[k] = Re(W_k * L_ref) as float for k < maxIter; prref[maxIter] is
// the validity flag (1.0 iff the orbit completed maxIter passes without
// tripping the 700 escape test).
kernel void refOrbit(device df* orb [[buffer(0)]],
                     device float* prref [[buffer(1)]],
                     constant Params& p [[buffer(2)]],
                     uint tid [[thread_position_in_grid]]) {
    if (tid != 0) return;
    prref[p.maxIter] = 0.0f;
    int x = p.W / 2, y = p.H / 2;                  // reference pixel = domain center
    df re = pixel_re(p, x, y);
    df im = pixel_im(p, x, y);
    if (re.hi == 0.0f && re.lo == 0.0f && im.hi == 0.0f && im.lo == 0.0f) return;
    df logRe = df_mul(df{0.5f, 0.0f},
                      df_log(df_add(df_mul(re, re), df_mul(im, im))));
    df logIm = df_atan2(im, re);
    orb[0] = logRe;
    orb[1] = logIm;
    df curRe = re, curIm = im;
    for (int k = 0; k <= p.maxIter; k++) {
        orb[2 + 2 * k]     = curRe;                // W_k
        orb[2 + 2 * k + 1] = curIm;
        if (k == p.maxIter) break;
        df powerRe = df_sub(df_mul(curRe, logRe), df_mul(curIm, logIm));
        df powerIm = df_add(df_mul(curRe, logIm), df_mul(curIm, logRe));
        prref[k] = powerRe.hi + powerRe.lo;
        if (df_gt_c(powerRe, POW700)) return;      // reference escaped: invalid
        cis cs = df_cis(powerIm);
        df e = df_exp(powerRe);
        df nRe = df_mul(e, cs.c);
        df nIm = df_mul(e, cs.s);
        curRe = nRe;
        curIm = nIm;
    }
    prref[p.maxIter] = 1.0f;                       // valid
}

kernel void fillColorPalettePerturb(device int* color [[buffer(0)]],
                                    constant Params& p [[buffer(1)]],
                                    device const df* orb [[buffer(2)]],
                                    device const float* prref [[buffer(3)]],
                                    uint tid [[thread_position_in_grid]]) {
    uint T = tid + uint(p.tOffset);
    if (T >= uint(p.n)) return;
    int x = int(T) % p.H;
    int y = int(T) / p.H;
    df re = pixel_re(p, x, y);
    df im = pixel_im(p, x, y);

    int shade;
    if (re.hi == 0.0f && re.lo == 0.0f && im.hi == 0.0f && im.lo == 0.0f) {
        shade = 0;                                       // CUDA dead-code quirk
    } else {
        // Per-pixel setup in DF: Log c, dL = Log c - L_ref, delta_0 = c - W_0.
        df logRe = df_mul(df{0.5f, 0.0f},
                          df_log(df_add(df_mul(re, re), df_mul(im, im))));
        df logIm = df_atan2(im, re);
        df dLre = df_sub(logRe, orb[0]);
        df dLim = df_sub(logIm, orb[1]);
        df s0re = df_sub(re, orb[2]);
        df s0im = df_sub(im, orb[3]);
        float Lr  = logRe.hi + logRe.lo;
        float Li  = logIm.hi + logIm.lo;
        float dLr = dLre.hi + dLre.lo;
        float dLi = dLim.hi + dLim.lo;
        float dre = s0re.hi + s0re.lo;
        float dim = s0im.hi + s0im.lo;

        // Exact float32 delta iteration (see block comment above).
        bool handoff = false;
        const float DM2 = PERT_DELTA_MAX * PERT_DELTA_MAX;
        for (int k = 0; k < p.maxIter; k++) {
            df W0r = orb[2 + 2 * k],     W0i = orb[3 + 2 * k];       // W_k
            df W1r = orb[4 + 2 * k],     W1i = orb[5 + 2 * k];       // W_{k+1}
            float w0r = W0r.hi + W0r.lo, w0i = W0i.hi + W0i.lo;
            float w1r = W1r.hi + W1r.lo, w1i = W1i.hi + W1i.lo;
            // eps = W_k * dL + delta * L
            float er = w0r * dLr - w0i * dLi + dre * Lr - dim * Li;
            float ei = w0r * dLi + w0i * dLr + dre * Li + dim * Lr;
            float pre = prref[k] + er;
            // Negated <= tests: NaN trips the handoff too (safe direction).
            if (!(pre <= POW700 - PERT_MARGIN)) { handoff = true; break; }
            if (!(dre * dre + dim * dim <= DM2)) { handoff = true; break; }
            // em1 = exp(eps) - 1
            float mr, mi;
            if (er * er + ei * ei < 0.0625f) {
                // 5th-order series, Horner with real coefficients:
                // em1 = eps * (1 + eps*(1/2 + eps*(1/6 + eps*(1/24 + eps/120))))
                float qr = 1.0f / 120.0f, qi = 0.0f;
                float tr, ti;
                tr = er * qr - ei * qi; ti = er * qi + ei * qr; qr = 1.0f / 24.0f + tr; qi = ti;
                tr = er * qr - ei * qi; ti = er * qi + ei * qr; qr = 1.0f / 6.0f  + tr; qi = ti;
                tr = er * qr - ei * qi; ti = er * qi + ei * qr; qr = 0.5f + tr;          qi = ti;
                tr = er * qr - ei * qi; ti = er * qi + ei * qr; qr = 1.0f + tr;          qi = ti;
                mr = er * qr - ei * qi;
                mi = er * qi + ei * qr;
            } else {
                float t = exp(er);
                mr = t * cos(ei) - 1.0f;
                mi = t * sin(ei);
            }
            // delta_{k+1} = W_{k+1} * em1
            float nr = w1r * mr - w1i * mi;
            float ni = w1r * mi + w1i * mr;
            dre = nr;
            dim = ni;
        }
        if (!handoff) {
            color[tid] = 255;    // completed: provably never escapes (see above)
            return;
        }

        // Exact DF fallback: verbatim fillColorPaletteDF loop, minus the
        // trapping shortcut (which cannot change output: trapped pixels
        // emit 255 either way).
        df nextRe = re, nextIm = im;
        bool toggleOverflow = false;
        int iters = 0;
        while (iters < p.maxIter && !toggleOverflow) {
            df powerRe = df_sub(df_mul(nextRe, logRe), df_mul(nextIm, logIm));
            df powerIm = df_add(df_mul(nextRe, logIm), df_mul(nextIm, logRe));
            if (df_gt_c(powerRe, POW700)) toggleOverflow = true;
            cis cs = df_cis(powerIm);
            df e = df_exp(powerRe);
            nextRe = df_mul(e, cs.c);
            nextIm = df_mul(e, cs.s);
            iters += 1;
        }
        shade = (255 * iters) / p.maxIter;
    }
    // color[] is chunk-local: index by tid, not by the absolute T.
    color[tid] = shade;
}

// ============================================================================
// fpx: 256-bit fixed-point arithmetic (deep-zoom reference orbit)
// ============================================================================
//
// Two's-complement 256-bit integers with P = 128 fractional bits: the value
// of fpx x is X / 2^128, where X is the signed integer in x.v (8 x 32-bit
// limbs, LSB first). Range |x| < 2^127 (~1.7e38), resolution 2^-128 (~2.9e-39).
//
// Why fixed-point: deep zoom needs pixel coordinates and a reference orbit
// accurate far beyond float64 and beyond double-float's ~48 bits. Decimal
// inputs are parsed exactly on the host into X; every op below is exact
// integer arithmetic except the final rounding of mul/div (<= 1 ulp each,
// half-up) and the transcendental series (truncation documented per
// function). No subnormal-flushing concerns anywhere: integer ops only.
//
// The transcendentals mirror the DF ones structurally (same reductions,
// same caps) so the deep reference orbit behaves like the DF reference
// wherever the two overlap:
//   fpx_exp  mirrors df_exp: cap at ln(1e15) -> 1e15, floor at -87 -> 0.
//   fpx_log  exponent reduction to m in [sqrt(1/2), sqrt(2)), atanh series.
//   fpx_cis  sign-symmetric 2*pi reduction + quadrant fold + cos/sin series.
//   fpx_atan reciprocal reduction + tan(pi/8) shift + alternating series.
//   fpx_atan2 quadrant semantics (fpx has no signed zeros; see fpx_atan2).
//
// fpx_to_float / fpx_from_float round to nearest (24-bit significand). They
// seed fpx_div's Newton iteration and the noisy-regime cis reduction, where
// float precision is immaterial (the surrounding algorithms recover it).
//
// Preconditions (all call sites guarantee):
//   fpx_div:        b != 0, |b| >= 2^-100 (normal float reciprocal seed),
//                   and |a/b| <= 2^127.
//   fpx_from_float: normal float, |d| <= 2^126.
//   fpx_log:        x > 0.
//   fpx_cis: exact 2*pi reduction for |x| < 2^64 (the reduction index
//     k = floor(|x|/2pi) is exact and r = |x| - k*2pi carries error
//     <= k * 2^-129); huge |x| degrades gracefully (float reduction, clamped
//     k, deterministic output) like df_cis's noisy regime.

struct fpx { uint v[8]; };

#define FPX_Z fpx{{0u,0u,0u,0u,0u,0u,0u,0u}}

// ==== BEGIN GENERATED fpx constants (metal/gen_fpx.py — do not edit) ====
#define FPX_ONE      fpx{{0x00000000u,0x00000000u,0x00000000u,0x00000000u,0x00000001u,0x00000000u,0x00000000u,0x00000000u}}
#define FPX_HALF     fpx{{0x00000000u,0x00000000u,0x00000000u,0x80000000u,0x00000000u,0x00000000u,0x00000000u,0x00000000u}}
#define FPX_TWO      fpx{{0x00000000u,0x00000000u,0x00000000u,0x00000000u,0x00000002u,0x00000000u,0x00000000u,0x00000000u}}
#define FPX_LN2      fpx{{0x03f2f6afu,0xc9e3b398u,0xd1cf79abu,0xb17217f7u,0x00000000u,0x00000000u,0x00000000u,0x00000000u}}
#define FPX_INV_LN2  fpx{{0xd23a7d12u,0x7d0ffda0u,0xb82fe177u,0x71547652u,0x00000001u,0x00000000u,0x00000000u,0x00000000u}}
#define FPX_PI       fpx{{0x03707345u,0x13198a2eu,0x85a308d3u,0x243f6a88u,0x00000003u,0x00000000u,0x00000000u,0x00000000u}}
#define FPX_PI2      fpx{{0x01b839a2u,0x898cc517u,0x42d18469u,0x921fb544u,0x00000001u,0x00000000u,0x00000000u,0x00000000u}}
#define FPX_TWO_PI   fpx{{0x06e0e689u,0x2633145cu,0x0b4611a6u,0x487ed511u,0x00000006u,0x00000000u,0x00000000u,0x00000000u}}
#define FPX_INV_2PI  fpx{{0x7d4d3770u,0x7f09d5f4u,0x9391054au,0x28be60dbu,0x00000000u,0x00000000u,0x00000000u,0x00000000u}}
#define FPX_2_OVER_PI fpx{{0xf534ddc1u,0xfc2757d1u,0x4e441529u,0xa2f9836eu,0x00000000u,0x00000000u,0x00000000u,0x00000000u}}
#define FPX_TAN_PI8  fpx{{0xea957d3eu,0xb2fb1366u,0xf3bcc908u,0x6a09e667u,0x00000000u,0x00000000u,0x00000000u,0x00000000u}}
#define FPX_PI8      fpx{{0xc06e0e69u,0x62633145u,0x10b4611au,0x6487ed51u,0x00000000u,0x00000000u,0x00000000u,0x00000000u}}
#define FPX_CAP34    fpx{{0xa9766195u,0xec5a3232u,0xff88555eu,0x89ed3ff3u,0x00000022u,0x00000000u,0x00000000u,0x00000000u}}
#define FPX_EXP_MIN  fpx{{0x00000000u,0x00000000u,0x00000000u,0x00000000u,0xffffffa9u,0xffffffffu,0xffffffffu,0xffffffffu}}
#define FPX_CAP_1E15 fpx{{0x00000000u,0x00000000u,0x00000000u,0x00000000u,0xa4c68000u,0x00038d7eu,0x00000000u,0x00000000u}}
#define FPX_POW700   fpx{{0x00000000u,0x00000000u,0x00000000u,0x00000000u,0x000002bcu,0x00000000u,0x00000000u,0x00000000u}}

// Series tables (flat 8-limb rows; load with fpxAt).
// exp: Horner in r with FPX_INV_EXP[n] = 1/n! (slot 0 = 1/0! = 1 is the
//      constant term — the series is e^r, not e^r - 1).
constant uint FPX_INV_EXP[31 * 8] = {
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x00000000, 0x00000000,   // 1/0!
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x00000000, 0x00000000,   // 1/1!
    0x00000000, 0x00000000, 0x00000000, 0x80000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/2!
    0xaaaaaaab, 0xaaaaaaaa, 0xaaaaaaaa, 0x2aaaaaaa, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/3!
    0xaaaaaaab, 0xaaaaaaaa, 0xaaaaaaaa, 0x0aaaaaaa, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/4!
    0x22222222, 0x22222222, 0x22222222, 0x02222222, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/5!
    0xb05b05b0, 0x05b05b05, 0x5b05b05b, 0x005b05b0, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/6!
    0xd00d00d0, 0x00d00d00, 0x0d00d00d, 0x000d00d0, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/7!
    0x1a01a01a, 0xa01a01a0, 0x01a01a01, 0x0001a01a, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/8!
    0x911ca003, 0x671f5583, 0xc74aad8e, 0x00002e3b, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/9!
    0x5b4fa99a, 0xd71cbbc0, 0x93edde27, 0x0000049f, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/10!
    0x1f92e0df, 0x138e3f9d, 0x99159fd5, 0x0000006b, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/11!
    0x6d4c3d68, 0x6c4bdaa2, 0xf76c77fc, 0x00000008, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/12!
    0x1c198e92, 0x43684be5, 0xb092309d, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/13!
    0x5d6f8a2f, 0x603e4e90, 0x0c9cba54, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/14!
    0x8ec32b58, 0x399dc0f8, 0x00d73f9f, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/15!
    0x88ec32b6, 0xf399dc0f, 0x000d73f9, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/16!
    0x53593029, 0x3b81856a, 0x0000ca96, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/17!
    0xcbbdd802, 0x3c31dcbe, 0x00000b41, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/18!
    0x0ab92651, 0xa4da340a, 0x00000097, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/19!
    0x808941ea, 0x950ae900, 0x00000007, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/20!
    0x73d5c630, 0x5c6e3bdb, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/21!
    0x6dfe14a5, 0x04338e5b, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/22!
    0x262c7034, 0x002ec368, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/23!
    0x01972f57, 0x0001f2cf, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/24!
    0xccdd1660, 0x000013f3, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/25!
    0x742fe352, 0x000000c4, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/26!
    0x46ac70b7, 0x00000007, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/27!
    0x42862899, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/28!
    0x024b3f31, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/29!
    0x0013932c, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/30!
};

// cos: Horner with w = r'^2; FPX_INV_COS[k] = (-1)^k/(2k)!  (the sign is
//      baked in — a positive table would be cosh).
constant uint FPX_INV_COS[21 * 8] = {
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x00000000, 0x00000000,   // (-1)^0/(2*0)!
    0x00000000, 0x00000000, 0x00000000, 0x80000000, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,   // (-1)^1/(2*1)!
    0xaaaaaaab, 0xaaaaaaaa, 0xaaaaaaaa, 0x0aaaaaaa, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // (-1)^2/(2*2)!
    0x4fa4fa50, 0xfa4fa4fa, 0xa4fa4fa4, 0xffa4fa4f, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,   // (-1)^3/(2*3)!
    0x1a01a01a, 0xa01a01a0, 0x01a01a01, 0x0001a01a, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // (-1)^4/(2*4)!
    0xa4b05666, 0x28e3443f, 0x6c1221d8, 0xfffffb60, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,   // (-1)^5/(2*5)!
    0x6d4c3d68, 0x6c4bdaa2, 0xf76c77fc, 0x00000008, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // (-1)^6/(2*6)!
    0xa29075d1, 0x9fc1b16f, 0xf36345ab, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,   // (-1)^7/(2*7)!
    0x88ec32b6, 0xf399dc0f, 0x000d73f9, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // (-1)^8/(2*8)!
    0x344227fe, 0xc3ce2341, 0xfffff4be, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,   // (-1)^9/(2*9)!
    0x808941ea, 0x950ae900, 0x00000007, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // (-1)^10/(2*10)!
    0x9201eb5b, 0xfbcc71a4, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,   // (-1)^11/(2*11)!
    0x01972f57, 0x0001f2cf, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // (-1)^12/(2*12)!
    0x8bd01cae, 0xffffff3b, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,   // (-1)^13/(2*13)!
    0x42862899, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // (-1)^14/(2*14)!
    0xffec6cd4, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,   // (-1)^15/(2*15)!
    0x0000050d, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // (-1)^16/(2*16)!
    0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,   // (-1)^17/(2*17)!
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // (-1)^18/(2*18)!
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // (-1)^19/(2*19)!
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // (-1)^20/(2*20)!
};
// sin: FPX_INV_SIN[k] = (-1)^k/(2k+1)!
constant uint FPX_INV_SIN[21 * 8] = {
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x00000000, 0x00000000,   // (-1)^0/(2*0+1)!
    0x55555555, 0x55555555, 0x55555555, 0xd5555555, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,   // (-1)^1/(2*1+1)!
    0x22222222, 0x22222222, 0x22222222, 0x02222222, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // (-1)^2/(2*2+1)!
    0x2ff2ff30, 0xff2ff2ff, 0xf2ff2ff2, 0xfff2ff2f, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,   // (-1)^3/(2*3+1)!
    0x911ca003, 0x671f5583, 0xc74aad8e, 0x00002e3b, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // (-1)^4/(2*4+1)!
    0xe06d1f21, 0xec71c062, 0x66ea602a, 0xffffff94, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,   // (-1)^5/(2*5+1)!
    0x1c198e92, 0x43684be5, 0xb092309d, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // (-1)^6/(2*6+1)!
    0x713cd4a8, 0xc6623f07, 0xff28c060, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,   // (-1)^7/(2*7+1)!
    0x53593029, 0x3b81856a, 0x0000ca96, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // (-1)^8/(2*8+1)!
    0xf546d9af, 0x5b25cbf5, 0xffffff68, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,   // (-1)^9/(2*9+1)!
    0x73d5c630, 0x5c6e3bdb, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // (-1)^10/(2*10+1)!
    0xd9d38fcc, 0xffd13c97, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,   // (-1)^11/(2*11+1)!
    0xccdd1660, 0x000013f3, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // (-1)^12/(2*12+1)!
    0xb9538f49, 0xfffffff8, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,   // (-1)^13/(2*13+1)!
    0x024b3f31, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // (-1)^14/(2*14+1)!
    0xffff5e59, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,   // (-1)^15/(2*15+1)!
    0x00000027, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // (-1)^16/(2*16+1)!
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // (-1)^17/(2*17+1)!
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // (-1)^18/(2*18+1)!
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // (-1)^19/(2*19+1)!
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // (-1)^20/(2*20+1)!
};
// atan: FPX_INV_ATAN[k] = 1/(2k+1); the alternating sign comes from
//       Horner with (-w), w = q^2.
constant uint FPX_INV_ATAN[51 * 8] = {
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*0+1)
    0x55555555, 0x55555555, 0x55555555, 0x55555555, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*1+1)
    0x33333333, 0x33333333, 0x33333333, 0x33333333, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*2+1)
    0x24924925, 0x49249249, 0x92492492, 0x24924924, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*3+1)
    0x1c71c71c, 0xc71c71c7, 0x71c71c71, 0x1c71c71c, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*4+1)
    0xd1745d17, 0x745d1745, 0x5d1745d1, 0x1745d174, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*5+1)
    0x13b13b14, 0x3b13b13b, 0xb13b13b1, 0x13b13b13, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*6+1)
    0x11111111, 0x11111111, 0x11111111, 0x11111111, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*7+1)
    0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*8+1)
    0x5e50d794, 0xe50d7943, 0x50d79435, 0x0d79435e, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*9+1)
    0x0c30c30c, 0xc30c30c3, 0x30c30c30, 0x0c30c30c, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*10+1)
    0x21642c86, 0x42c8590b, 0x8590b216, 0x0b21642c, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*11+1)
    0x70a3d70a, 0xa3d70a3d, 0xd70a3d70, 0x0a3d70a3, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*12+1)
    0x5ed097b4, 0xed097b42, 0xd097b425, 0x097b425e, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*13+1)
    0x3dcb08d4, 0xd3dcb08d, 0x8d3dcb08, 0x08d3dcb0, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*14+1)
    0x10842108, 0x84210842, 0x21084210, 0x08421084, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*15+1)
    0xf07c1f08, 0x7c1f07c1, 0x1f07c1f0, 0x07c1f07c, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*16+1)
    0x07507507, 0x75075075, 0x50750750, 0x07507507, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*17+1)
    0x45306eb4, 0x5306eb3e, 0x306eb3e4, 0x06eb3e45, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*18+1)
    0x06906907, 0x69069069, 0x90690690, 0x06906906, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*19+1)
    0x7063e706, 0x63e7063e, 0xe7063e70, 0x063e7063, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*20+1)
    0x417d05f4, 0xf417d05f, 0x5f417d05, 0x05f417d0, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*21+1)
    0x05b05b06, 0x5b05b05b, 0xb05b05b0, 0x05b05b05, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*22+1)
    0x572620ae, 0x882b9310, 0xe4c415c9, 0x0572620a, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*23+1)
    0x97829cbc, 0x0a72f053, 0xcbc14e5e, 0x05397829, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*24+1)
    0x05050505, 0x05050505, 0x05050505, 0x05050505, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*25+1)
    0xe304d487, 0x4873ecad, 0xcade304d, 0x04d4873e, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*26+1)
    0x904a7905, 0x4a7904a7, 0x7904a790, 0x04a7904a, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*27+1)
    0x1f7047dc, 0xf7047dc1, 0x7047dc11, 0x047dc11f, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*28+1)
    0x5270d045, 0x15b1e5f7, 0xdd49c341, 0x0456c797, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*29+1)
    0xf368eb04, 0x4325c53e, 0xef368eb0, 0x04325c53, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*30+1)
    0x04104104, 0x41041041, 0x10410410, 0x04104104, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*31+1)
    0x03f03f04, 0x3f03f03f, 0xf03f03f0, 0x03f03f03, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*32+1)
    0x5f85bb39, 0x40f4898d, 0x7e16ece5, 0x03d22635, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*33+1)
    0xb5cc0ed7, 0xc0ed7303, 0xd7303b5c, 0x03b5cc0e, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*34+1)
    0x4481cd85, 0x240e6c2b, 0x2073615a, 0x039b0ad1, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*35+1)
    0xe070381c, 0x070381c0, 0x70381c0e, 0x0381c0e0, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*36+1)
    0xd0369d03, 0x369d0369, 0x9d0369d0, 0x0369d036, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*37+1)
    0xd4c77b03, 0x3531dec0, 0x0d4c77b0, 0x03531dec, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*38+1)
    0x474a881a, 0xa5440cf6, 0xa2067b23, 0x033d91d2, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*39+1)
    0x74f03291, 0xa4587e6b, 0x9add3c0c, 0x0329161f, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*40+1)
    0x65c87b60, 0x6f0940c5, 0xed7e7534, 0x03159721, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*41+1)
    0x03030303, 0x03030303, 0x03030303, 0x03030303, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*42+1)
    0x149902f1, 0xf149902f, 0x2f149902, 0x02f14990, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*43+1)
    0xe05c0b81, 0xc0b81702, 0x81702e05, 0x02e05c0b, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*44+1)
    0x02d02d03, 0x2d02d02d, 0xd02d02d0, 0x02d02d02, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*45+1)
    0xb02c0b03, 0x2c0b02c0, 0x0b02c0b0, 0x02c0b02c, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*46+1)
    0x46102b1e, 0x6102b1da, 0x102b1da4, 0x02b1da46, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*47+1)
    0x02a3a0fd, 0xa0fd5c5f, 0x5c5f02a3, 0x02a3a0fd, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*48+1)
    0xa57eb503, 0x295fad40, 0x0a57eb50, 0x0295fad4, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*49+1)
    0x30288df1, 0xc83cd4e9, 0xac5b3f5d, 0x0288df0c, 0x00000000, 0x00000000, 0x00000000, 0x00000000,   // 1/(2*50+1)
};
// ==== END GENERATED fpx constants ====

// ---- load helper for the flat generated tables ---------------------------
inline fpx fpxAt(constant uint* tbl, int i) {
    fpx r;
    for (int k = 0; k < 8; k++) r.v[k] = tbl[i * 8 + k];
    return r;
}

// ---- basic arithmetic (exact) ---------------------------------------------

fpx fpx_add(fpx a, fpx b) {
    fpx r = FPX_Z;
    uint carry = 0;
    for (int i = 0; i < 8; i++) {
        uint s = a.v[i] + carry;
        uint c1 = (s < a.v[i]) ? 1u : 0u;
        uint t = s + b.v[i];
        uint c2 = (t < s) ? 1u : 0u;
        r.v[i] = t;
        carry = c1 + c2;
    }
    return r;
}

fpx fpx_sub(fpx a, fpx b) {
    fpx r = FPX_Z;
    uint borrow = 0;
    for (int i = 0; i < 8; i++) {
        uint d = a.v[i] - b.v[i];
        uint b1 = (a.v[i] < b.v[i]) ? 1u : 0u;
        uint e = d - borrow;
        uint b2 = (d < borrow) ? 1u : 0u;
        r.v[i] = e;
        borrow = b1 + b2;
    }
    return r;
}

fpx fpx_neg(fpx a) {
    fpx r = FPX_Z;
    uint carry = 1;
    for (int i = 0; i < 8; i++) {
        uint t = ~a.v[i];
        uint s = t + carry;
        carry = (s < t) ? 1u : 0u;
        r.v[i] = s;
    }
    return r;
}

inline bool fpx_is_neg(fpx a) { return (a.v[7] & 0x80000000u) != 0; }

inline int fpx_sign(fpx a) {
    bool z = true;
    for (int i = 0; i < 8; i++) if (a.v[i] != 0u) { z = false; break; }
    if (z) return 0;
    return fpx_is_neg(a) ? -1 : 1;
}

inline bool fpx_is_zero(fpx a) { return fpx_sign(a) == 0; }

inline fpx fpx_abs(fpx a) { return fpx_is_neg(a) ? fpx_neg(a) : a; }

// unsigned magnitude comparison (operands must be non-negative)
int fpx_cmp_mag(fpx a, fpx b) {
    for (int i = 7; i >= 0; i--) {
        if (a.v[i] != b.v[i]) return (a.v[i] > b.v[i]) ? 1 : -1;
    }
    return 0;
}

int fpx_cmp(fpx a, fpx b) {
    int sa = fpx_sign(a), sb = fpx_sign(b);
    if (sa != sb) return (sa < sb) ? -1 : 1;
    if (sa == 0) return 0;
    int c = fpx_cmp_mag(fpx_abs(a), fpx_abs(b));
    return (sa < 0) ? -c : c;
}

bool fpx_gt(fpx a, fpx b) { return fpx_cmp(a, b) > 0; }
bool fpx_lt(fpx a, fpx b) { return fpx_cmp(a, b) < 0; }
bool fpx_eq(fpx a, fpx b) { return fpx_cmp(a, b) == 0; }

// multiply: round(a*b / 2^128), half-up on the magnitude (ties away from
// zero — matches the generator's nint). The 512-bit schoolbook product is
// only correct inside the retained window for NON-NEGATIVE operands (the
// two's-complement high bits are not sign-extension), so multiply the
// magnitudes and apply the sign afterwards. Full 512-bit product (exact);
// the fpx result is product bits [128, 384) — limbs p[4..11] — rounded on
// product bit 127 (bit 31 of p[3]). <= 0.5 ulp error.
fpx fpx_mul_mag(fpx a, fpx b) {           // a, b >= 0
    uint p[16] = {0};
    for (int i = 0; i < 8; i++) {
        uint carry = 0;
        for (int j = 0; j < 8; j++) {
            unsigned long t = (unsigned long)a.v[i] * b.v[j] + p[i + j] + carry;
            p[i + j] = uint(t);
            carry = uint(t >> 32);
        }
        int k = i + 8;
        while (carry != 0u && k < 16) {
            unsigned long t = (unsigned long)p[k] + carry;
            p[k] = uint(t);
            carry = uint(t >> 32);
            k++;
        }
    }
    fpx r = FPX_Z;
    uint carry = ((p[3] & 0x80000000u) != 0u) ? 1u : 0u;   // round bit: product bit 127
    for (int i = 0; i < 8; i++) {
        uint s = p[4 + i] + carry;
        carry = (s < p[4 + i]) ? 1u : 0u;
        r.v[i] = s;
    }
    return r;   // carry out of the top limb: overflow (guarded by callers)
}

fpx fpx_mul(fpx a, fpx b) {
    fpx m = fpx_mul_mag(fpx_abs(a), fpx_abs(b));
    return (fpx_is_neg(a) != fpx_is_neg(b)) ? fpx_neg(m) : m;
}

// left shift by k bits (0 <= k <= 255); bits shifted out are lost
fpx fpx_shl(fpx a, int k) {
    fpx r = FPX_Z;
    if (k <= 0) return a;
    if (k >= 256) return r;
    int li = k >> 5, bi = k & 31;
    for (int i = 0; i < 8; i++) {
        int j = i - li;
        if (j >= 0 && j < 8) {
            uint val = a.v[j] << bi;
            if (bi != 0 && j - 1 >= 0) val |= a.v[j - 1] >> (32 - bi);
            r.v[i] = val;
        }
    }
    return r;
}

// arithmetic right shift by k bits (0 <= k <= 255), sign-filling
fpx fpx_shr(fpx a, int k) {
    fpx r = FPX_Z;
    if (k <= 0) return a;
    uint fill = fpx_is_neg(a) ? 0xFFFFFFFFu : 0u;
    if (k >= 256) {
        for (int i = 0; i < 8; i++) r.v[i] = fill;
        return r;
    }
    int li = k >> 5, bi = k & 31;
    for (int i = 0; i < 8; i++) {
        int j = i + li;
        if (j >= 8) { r.v[i] = fill; continue; }
        uint val = a.v[j] >> bi;
        if (bi != 0) {
            if (j + 1 < 8) val |= a.v[j + 1] << (32 - bi);
            else          val |= fill << (32 - bi);
        }
        r.v[i] = val;
    }
    return r;
}

// real-integer -> fpx: the value n is stored as n * 2^128, i.e. n lives in
// the integer-part limbs (v[4], v[5]); |n| < 2^63 so it never reaches v[6].
fpx fpx_from_int64(long n) {
    bool neg = n < 0;
    unsigned long m = neg ? (unsigned long)(-(n + 1)) + 1u : (unsigned long)n;
    fpx r = FPX_Z;
    r.v[4] = uint(m);
    r.v[5] = uint(m >> 32);
    return neg ? fpx_neg(r) : r;
}

// right shift with round-half-up (1 <= s <= 127). Used only on non-negative
// values in this file (log reduction, exp scaling), where it is exact
// rounding of the discarded bits. h = raw integer 2^(s-1) (the half-ulp of a
// >> s), built directly so it does not depend on fpx_from_int64's scaling.
fpx fpx_shr_round(fpx a, int s) {
    fpx h = FPX_Z;
    int li = (s - 1) >> 5, bi = (s - 1) & 31;     // 0 <= s-1 <= 126
    h.v[li] = 1u << bi;
    return fpx_shr(fpx_add(a, h), s);
}

// fpx -> float, round to nearest (24-bit significand). MSL has no double;
// float is all the Newton seed / noisy-regime reductions need.
float fpx_to_float(fpx a) {
    bool neg = fpx_is_neg(a);
    fpx m = neg ? fpx_neg(a) : a;
    int t = -1;                                  // index of top set bit
    for (int i = 7; i >= 0; i--) {
        if (m.v[i] != 0u) { t = i * 32 + (31 - clz(m.v[i])); break; }
    }
    if (t < 0) return 0.0f;
    int l = t - 23;
    if (l < 0) l = 0;                            // gather bits [l, t] (<= 24)
    unsigned long mant = 0;
    // high limb first: mant = (mant << nb) | part must land the top window
    // bits (near t) in the high positions, so iterate i descending.
    for (int i = 7; i >= 0; i--) {
        int lo = i * 32, hi = lo + 32;
        if (hi > l && lo <= t) {
            int a0 = max(lo, l) - lo;
            int a1 = min(hi, t + 1) - lo;
            int nb = a1 - a0;
            uint part = (m.v[i] >> a0) &
                ((nb == 32) ? 0xFFFFFFFFu : ((1u << nb) - 1u));
            mant = (mant << nb) | (unsigned long)part;
        }
    }
    // A ~ mant * 2^l, value = A / 2^128 ~ mant * 2^(l - 128)
    float d = ldexp(float(mant), l - 128);
    return neg ? -d : d;
}

// exact float -> fpx for normal floats with |d| <= 2^126 (round to nearest,
// half-up). Denormals / inf / nan map to zero (never used).
fpx fpx_from_float(float d) {
    unsigned int bits = as_type<uint>(d);
    uint sign = bits >> 31;
    int ex = int((bits >> 23) & 0xFFu);
    uint mant = bits & 0x7FFFFFu;
    if (ex == 0 || ex == 0xFF) return FPX_Z;
    unsigned long m = (1UL << 23) | mant;            // 24-bit significand
    int sh = ex - 22;                            // value*2^128 = m * 2^sh
    fpx r = FPX_Z;
    if (sh >= 0) {
        for (int i = 0; i < 8; i++) {
            int lo = i * 32 - sh;                // window into m: [lo, lo+32)
            int hi = lo + 32;
            if (hi > 0 && lo < 24) {
                int l = (lo > 0) ? lo : 0;
                int h = (hi < 24) ? hi : 24;
                unsigned long part = (m >> l) & ((1UL << (h - l)) - 1UL);
                uint shift = (lo < 0) ? uint(-lo) : 0u;
                r.v[i] = uint(part << shift);
            }
        }
    } else {
        int k = -sh;
        if (k < 63) {                            // m < 2^24: k >= 63 -> zero
            unsigned long q = m >> k;
            unsigned long rem = m & ((1UL << k) - 1UL);
            if ((rem << 1) >= (1UL << k)) q += 1;
            r.v[0] = uint(q);
            r.v[1] = uint(q >> 32);
        }
    }
    if (sign != 0u) r = fpx_neg(r);
    return r;
}

// fpx -> df pair: round to float, then round the exact fpx residual to float
// as well (~48 bits combined). Deep-zoom fpx reference orbits are emitted in
// the same orb df format as refOrbit, so the float32 delta loop consumes
// them unchanged. Requires the value to round-trip through fpx_from_float
// (|v| <= 2^126); the reference orbit is capped at 1e15 by fpx_exp, so this
// holds. Tiny values yield df{0, lo} (fpx_from_float maps denormals to zero)
// which df ops handle like any other pair.
df fpx_to_df(fpx a) {
    float hi = fpx_to_float(a);
    float lo = fpx_to_float(fpx_sub(a, fpx_from_float(hi)));
    return df{hi, lo};
}

// divide: a / b, round to nearest. Newton reciprocal from a 24-bit float
// seed — the relative error squares per step (2^-24 -> 2^-48 -> 2^-96), but
// the fpx roundings of the iteration floor y at ~2^-129 ABSOLUTE, so
// q = a*y carries |a|*2^-129 of error — unbounded for large |a|. The
// residual correction q += r*y (r = a - b*q) cancels it: r*y = r/b recovers
// the true quotient correction regardless of magnitude. A final remainder
// check against |b|/2 pins the last ulp to nearest.
fpx fpx_div(fpx a, fpx b) {
    int sa = fpx_sign(a), sb = fpx_sign(b);
    if (sa == 0 || sb == 0) return FPX_Z;        // guarded by callers
    fpx ma = fpx_abs(a), mb = fpx_abs(b);
    float db = fpx_to_float(mb);
    fpx y = fpx_from_float(1.0f / db);
    for (int it = 0; it < 3; it++) {             // y <- y * (2 - mb*y)
        fpx t = fpx_sub(FPX_TWO, fpx_mul(mb, y));
        y = fpx_mul(y, t);
    }
    fpx q = fpx_mul(ma, y);
    fpx r = fpx_sub(ma, fpx_mul(mb, q));         // |r| <= ~|b|
    q = fpx_add(q, fpx_mul(r, y));               // residual correction
    r = fpx_sub(ma, fpx_mul(mb, q));             // |r| <= ~|b|/2 + noise
    fpx halfb = fpx_shr(mb, 1);                  // mb >= 0: arithmetic == logical
    if (fpx_cmp_mag(fpx_abs(r), halfb) > 0) {
        q = (fpx_sign(r) > 0) ? fpx_add(q, FPX_ONE) : fpx_sub(q, FPX_ONE);
    }
    return ((sa > 0) == (sb > 0)) ? q : fpx_neg(q);
}

// ---- transcendentals (mirror the DF structure; see section header) --------

// exp(x): mirrors df_exp — cap at ln(1e15) -> 1e15, floor at -87 -> 0.
// k = floor(x/ln2): the fpx product x*FPX_INV_LN2 carries <= 2^-124 absolute
// error under the cap, so the floor — the arithmetic right shift by 128 — is
// exact (test inputs stay far from integer ties; the generator asserts it).
// r = x - k*ln2 in [0, ln2); e^r by a 30-term Horner series with 1/n!
// coefficients (truncation <= ln2^31/31! ~ 2^-147; roundings accumulate
// geometrically, ~3 ulp of p since r < 1); 2^k by an exact k-bit left shift
// (k <= 49 under the cap) or a rounding right shift (k >= -126 under the
// floor). The cap/floor bound k to [-126, 49], so no k clamp is needed.
fpx fpx_exp(fpx x) {
    if (fpx_gt(x, FPX_CAP34)) return FPX_CAP_1E15;
    if (fpx_lt(x, FPX_EXP_MIN)) return FPX_Z;
    fpx q = fpx_mul(x, FPX_INV_LN2);
    fpx kf = fpx_shr(q, 128);                    // floor(q), |k| <= 126: one limb
    long k = fpx_is_neg(kf) ? -((long)((~kf.v[0]) + 1u)) : (long)kf.v[0];
    fpx r = fpx_sub(x, fpx_mul(fpx_from_int64(k), FPX_LN2));
    fpx p = fpxAt(FPX_INV_EXP, 29);
    for (int n = 28; n >= 0; n--) {
        p = fpx_add(fpx_mul(p, r), fpxAt(FPX_INV_EXP, n));
    }
    if (k >= 0) return fpx_shl(p, int(k));
    return fpx_shr_round(p, int(-k));
}

// log(x), x > 0: exponent reduction m = x * 2^-e in [1, 2) (exact scaling),
// sqrt(2) test by squaring (m >= sqrt(2) <=> m^2 >= 2, halving m and bumping
// e), then ln(m) = 2*atanh(u) with u = (m-1)/(m+1), |u| <= 0.1716: 30-term
// Horner series (truncation <= 2u*w^30/61 ~ 2^-159), plus e*ln2.
fpx fpx_log(fpx x) {
    int t = -1;                                  // top set bit of x
    for (int i = 7; i >= 0; i--) {
        if (x.v[i] != 0u) { t = i * 32 + (31 - clz(x.v[i])); break; }
    }
    // t >= 0 for x > 0 (precondition)
    fpx m;
    int e;
    if (t <= 128) { m = fpx_shl(x, 128 - t); e = t - 128; }
    else          { m = fpx_shr_round(x, t - 128); e = t - 128; }
    fpx m2 = fpx_mul(m, m);
    if (fpx_cmp(m2, FPX_TWO) >= 0) { m = fpx_shr_round(m, 1); e += 1; }
    fpx u = fpx_div(fpx_sub(m, FPX_ONE), fpx_add(m, FPX_ONE));
    fpx w = fpx_mul(u, u);
    fpx p = fpxAt(FPX_INV_ATAN, 29);
    for (int n = 28; n >= 0; n--) {
        p = fpx_add(fpx_mul(p, w), fpxAt(FPX_INV_ATAN, n));
    }
    fpx result = fpx_mul(fpx_mul(FPX_TWO, u), p);
    return fpx_add(result, fpx_mul(fpx_from_int64(e), FPX_LN2));
}

// atan(q): reciprocal reduction for |q| > 1 (atan q = sign(q)*pi/2 -
// atan(1/q)), then at most one tan(pi/8) shift:
//   atan(q) = pi/8 + atan((q - tan8)/(1 + q*tan8))   maps (tan8, 1] to (0, tan8]
// then the alternating 51-term series atan(q) = q * sum (-w)^k/(2k+1) with
// w = q^2 <= tan(pi/8)^2 = 0.1716 (truncation <= w^51/103 ~ 2^-134).
fpx fpx_atan(fpx q) {
    int sq = fpx_sign(q);
    if (sq == 0) return FPX_Z;
    fpx aq = fpx_abs(q);
    fpx off = FPX_Z;
    bool recip = false;
    if (fpx_cmp(aq, FPX_ONE) > 0) {
        recip = true;
        off = FPX_PI2;
        aq = fpx_div(FPX_ONE, aq);
    }
    if (fpx_cmp(aq, FPX_TAN_PI8) > 0) {
        off = fpx_add(off, FPX_PI8);
        aq = fpx_div(fpx_sub(aq, FPX_TAN_PI8),
                     fpx_add(FPX_ONE, fpx_mul(aq, FPX_TAN_PI8)));
    }
    fpx w = fpx_mul(aq, aq);
    fpx nw = fpx_neg(w);
    fpx p = fpxAt(FPX_INV_ATAN, 50);
    for (int n = 49; n >= 0; n--) {
        p = fpx_add(fpx_mul(p, nw), fpxAt(FPX_INV_ATAN, n));
    }
    fpx a = fpx_mul(aq, p);
    fpx r = recip ? fpx_sub(off, a) : fpx_add(a, off);
    return (sq < 0) ? fpx_neg(r) : r;
}

// atan2(y, x), quadrant semantics. fpx has no signed zeros: atan2(0, x<0)
// returns +pi for y >= 0 and -pi for y < 0 (C99 distinguishes via the sign
// of zero; the renderer never feeds an exact zero there — the reference and
// pixel orbits stay away from the negative real axis by construction of the
// test views). atan2(0, 0) = 0.
fpx fpx_atan2(fpx y, fpx x) {
    int sx = fpx_sign(x), sy = fpx_sign(y);
    if (sx == 0) {
        if (sy == 0) return FPX_Z;
        return (sy > 0) ? FPX_PI2 : fpx_neg(FPX_PI2);
    }
    fpx a = fpx_atan(fpx_div(y, x));
    if (sx > 0) return a;
    fpx piOff = (sy >= 0) ? FPX_PI : fpx_neg(FPX_PI);
    if (sy == 0) return piOff;
    return fpx_add(a, piOff);
}

struct fpxcis { fpx c; fpx s; };

// (cos x, sin x). Reduction: k = floor(|x| * FPX_INV_2PI). For |x| < 2^64
// the product carries < 2^-65 absolute error, so k is exact unless |x|/2pi
// sits within 2^-65 of an integer — and an off-by-one k is harmless: r shifts
// by 2pi and the quadrant index n shifts by 4, leaving rp and the m4
// transform unchanged. r = |x| - k*2pi lies in [0, 2pi] with error
// <= k * 2^-129 (FPX_TWO_PI rounding). Quadrant fold n = round(r*2/pi) in
// {0..4}, rp = r - n*pi/2 in [-pi/4, pi/4], then 17-term cos/sin Horner
// series in w = rp^2 (w <= 0.617: truncation <= w^17/34! ~ 2^-137 for cos,
// ~ 2^-143 for sin), m4 = n mod 4 quadrant transform, and the odd symmetry
// s(-x) = -s(x) for negative x. For |x| >= 2^64 the reduction falls back to
// float (k clamped, rp clamped to +-pi/8 so the series stays bounded):
// deterministic noise, like df_cis's noisy regime.
fpxcis fpx_cis(fpx x) {
    bool neg = fpx_is_neg(x);
    fpx a = neg ? fpx_neg(x) : x;
    bool small = (a.v[6] | a.v[7]) == 0u;   // real |x| < 2^64 <=> int < 2^192
    fpx q = fpx_mul(a, FPX_INV_2PI);
    long k;
    if (small) {
        fpx kf = fpx_shr(q, 128);                // exact floor; k < 2^62
        unsigned long ku = (unsigned long)kf.v[0] | ((unsigned long)kf.v[1] << 32);
        k = (long)ku;
    } else {
        k = (long)floor(fpx_to_float(q) + 0.5f); // float reduction (noisy regime)
        if (k > ((long)1 << 40)) k = ((long)1 << 40);
        if (k < -((long)1 << 40)) k = -((long)1 << 40);
    }
    fpx r = fpx_sub(a, fpx_mul(fpx_from_int64(k), FPX_TWO_PI));
    fpx q2 = fpx_mul(r, FPX_2_OVER_PI);
    long n = (long)floor(fpx_to_float(q2) + 0.5f);      // {0..4} exact path
    fpx rp = fpx_sub(r, fpx_mul(fpx_from_int64(n), FPX_PI2));
    if (!small && fpx_cmp_mag(fpx_abs(rp), FPX_PI8) > 0) {
        rp = fpx_is_neg(rp) ? FPX_PI8 : fpx_neg(FPX_PI8);   // noisy-path series guard
    }
    fpx w = fpx_mul(rp, rp);
    fpx pc = fpxAt(FPX_INV_COS, 16);
    for (int i = 15; i >= 0; i--) {
        pc = fpx_add(fpx_mul(pc, w), fpxAt(FPX_INV_COS, i));
    }
    fpx ps = fpxAt(FPX_INV_SIN, 16);
    for (int i = 15; i >= 0; i--) {
        ps = fpx_add(fpx_mul(ps, w), fpxAt(FPX_INV_SIN, i));
    }
    fpx sv = fpx_mul(rp, ps);
    fpx c, s;
    int m4 = ((n % 4) + 4) % 4;
    if (m4 == 1)      { c = fpx_neg(sv); s = pc; }
    else if (m4 == 2) { c = fpx_neg(pc); s = fpx_neg(sv); }
    else if (m4 == 3) { c = sv;          s = fpx_neg(pc); }
    else              { c = pc;          s = sv; }
    if (neg) s = fpx_neg(s);
    return fpxcis{c, s};
}

// ============================================================================
// fpx self-test: evaluate each vector at its op (buffer 3), write the 8
// result limbs back. Op encoding matches metal/gen_fpx.py: 0 add, 1 sub,
// 2 mul, 3 div, 4 exp, 5 log, 6 atan2(y,x), 7 cis_c, 8 cis_s. One thread
// per vector. The host compares against mpmath ground truth (computed from
// the fpx-rounded operands) within a per-op ulp budget.
// ============================================================================

kernel void selftestFpx(device uint* out [[buffer(0)]],
                        constant uint* xs [[buffer(1)]],
                        constant uint* ys [[buffer(2)]],
                        constant int* ops [[buffer(3)]],
                        uint id [[thread_position_in_grid]]) {
    fpx x, y;
    for (int k = 0; k < 8; k++) { x.v[k] = xs[id * 8 + k]; y.v[k] = ys[id * 8 + k]; }
    fpx r;
    int fn = ops[id];
    if (fn == 0)      r = fpx_add(x, y);
    else if (fn == 1) r = fpx_sub(x, y);
    else if (fn == 2) r = fpx_mul(x, y);
    else if (fn == 3) r = fpx_div(x, y);
    else if (fn == 4) r = fpx_exp(x);
    else if (fn == 5) r = fpx_log(x);
    else if (fn == 6) r = fpx_atan2(x, y);   // buffer1 holds y, buffer2 holds x (gen emits atan2(y,x) as a=y,b=x)
    else if (fn == 7) r = fpx_cis(x).c;
    else              r = fpx_cis(x).s;
    for (int k = 0; k < 8; k++) out[id * 8 + k] = r.v[k];
}

// Deep-zoom reference orbit, in two kernels sharing the refOrbit orb/prref
// contract (defined above the fpx section, which both need), but iterating
// W_0..W_maxIter in 256-bit fixed point from the exact decimal center rather
// than from the DF pixel_re/pixel_im of the center pixel — at deep eps the DF
// coordinate rounds every pixel onto the center, which is exactly what deep
// zoom must avoid.
//
// Why two kernels: MTLCompilerService segfaults inside libLLVM (SIGSEGV at
// 0x8 in a MachineFunctionPass) on several formulations of this computation.
// Bisected against a minimal probe library; the crash needs a control-flow
// join (early return or if-wrap) in the same kernel as fpx_atan2, and a
// third form hits it with fpx_to_df of a buffer-loaded value inside the
// orbit kernel. The split below keeps each kernel to a formulation that
// compiles: refOrbitDeepLref is branchless (log + atan2 + the orb[0]/orb[1]
// df pair), refOrbitDeep carries the early returns and the orbit loop only,
// taking L_ref back as limbs. Verified numerically identical to the merged
// form by the selftest cross-check against refOrbit.
//
// The center limbs arrive through a dedicated `center` buffer (16 uints:
// centerRe in [0..7], centerIm in [8..15]) rather than through Params, even
// though p.centerRe / p.centerIm hold the same values — constant-struct
// member reads feeding fpx_atan2 are another crashing form. The host fills
// both copies from the same parsed limbs.
//
// refOrbitDeepLref: L_ref = Log c_ref = (0.5*log(re^2+im^2), atan2(im, re))
// in fpx, emitted as the orb[0]/orb[1] df pair and as raw limbs in lref[0..15]
// for refOrbitDeep. Branchless: a degenerate center produces finite garbage
// that refOrbitDeep's guards discard.
kernel void refOrbitDeepLref(device df* orb [[buffer(0)]],
                             device uint* lref [[buffer(1)]],
                             constant uint* center [[buffer(2)]],
                             uint id [[thread_position_in_grid]]) {
    fpx re, im;
    for (int k = 0; k < 8; k++) {
        re.v[k] = center[id * 16 + k];
        im.v[k] = center[id * 16 + 8 + k];
    }
    fpx m2 = fpx_add(fpx_mul(re, re), fpx_mul(im, im));
    fpx logRe = fpx_mul(FPX_HALF, fpx_log(m2));
    fpx logIm = fpx_atan2(im, re);
    orb[0] = fpx_to_df(logRe);
    orb[1] = fpx_to_df(logIm);
    for (int k = 0; k < 8; k++) lref[id * 16 + k] = logRe.v[k];
    for (int k = 0; k < 8; k++) lref[id * 16 + 8 + k] = logIm.v[k];
}

// refOrbitDeep: the orbit itself. Each W_k / Re(W_k*L_ref) is rounded to the
// df/float orb format via fpx_to_df / fpx_to_float, so
// fillColorPalettePerturbDeep consumes it exactly like the DF reference.
// Escape test is the exact fpx comparison against 700 (refOrbit's df_gt_c
// equivalent). Degenerate centers (zero, or re^2+im^2 underflowing the fpx
// ulp) leave the validity flag at 0 and the host falls back.
kernel void refOrbitDeep(device df* orb [[buffer(0)]],
                         device float* prref [[buffer(1)]],
                         constant Params& p [[buffer(2)]],
                         constant uint* center [[buffer(3)]],
                         constant uint* lref [[buffer(4)]],
                         uint tid [[thread_position_in_grid]]) {
    if (tid != 0) return;
    prref[p.maxIter] = 0.0f;
    fpx re, im;
    for (int k = 0; k < 8; k++) {
        re.v[k] = center[k];
        im.v[k] = center[8 + k];
    }
    if (fpx_eq(re, FPX_Z) && fpx_eq(im, FPX_Z)) return;
    fpx m2 = fpx_add(fpx_mul(re, re), fpx_mul(im, im));
    if (fpx_eq(m2, FPX_Z)) return;                 // |c| below the fpx ulp
    fpx logRe, logIm;
    for (int k = 0; k < 8; k++) {
        logRe.v[k] = lref[k];
        logIm.v[k] = lref[8 + k];
    }
    fpx curRe = re, curIm = im;
    for (int k = 0; k <= p.maxIter; k++) {
        orb[2 + 2 * k]     = fpx_to_df(curRe);     // W_k
        orb[2 + 2 * k + 1] = fpx_to_df(curIm);
        if (k == p.maxIter) break;
        fpx powerRe = fpx_sub(fpx_mul(curRe, logRe), fpx_mul(curIm, logIm));
        fpx powerIm = fpx_add(fpx_mul(curRe, logIm), fpx_mul(curIm, logRe));
        prref[k] = fpx_to_float(powerRe);
        if (fpx_gt(powerRe, FPX_POW700)) return;   // reference escaped: invalid
        fpxcis cs = fpx_cis(powerIm);
        fpx e = fpx_exp(powerRe);
        curRe = fpx_mul(e, cs.c);
        curIm = fpx_mul(e, cs.s);
    }
    prref[p.maxIter] = 1.0f;                       // valid
}

// Deep-zoom perturbation: the same float32 delta iteration as
// fillColorPalettePerturb, but the per-pixel setup avoids the DF pixel
// coordinates entirely — at deep eps those round every pixel onto the center
// (df carries ~48 bits; pixel offsets below |c|*2^-48 vanish). Instead the
// pixel offset is built exactly from the fpx epsilon:
//   offset = eps * (2x/W - 1,  1 - 2y/H)          (matches pixel_re/im for
//                                                  the square c±eps domain)
//   delta_0 = offset                              (W_0 = c_ref, so
//                                                  c - W_0 = offset exactly)
//   dL = Log(1 + u) - 0 with u = offset / c_ref, via the 3-term series
//   u - u^2/2 + u^3/3. The host only engages this kernel when
//   |c_ref| >= 64*eps, so |u| <= sqrt(2)/64 and the truncation error
//   u^4/4 <= 6e-9 absolute — far below the float32 delta noise floor.
//
// The handoff fallback iterates the pixel's own orbit in fpx from its exact
// c (see the fallback body): at deep eps a DF restart cannot carry the
// per-pixel information — dL and the offset both fall below df ulps of the
// reference quantities, collapsing handed-off pixels onto shared orbits.
//
// The CUDA all-zero-c shade-0 quirk cannot trigger here: it needs a pixel
// coordinate of exactly zero, i.e. |offset| = |c_ref|, which the host's
// |c_ref| >= 64*eps guard rules out.
//
// center buffer (24 uints): centerRe[0..7], centerIm[8..15], epsRe[16..23] —
// eps arrives via the buffer, not Params, for the same MTLCompilerService
// reasons documented at refOrbitDeepLref.
kernel void fillColorPalettePerturbDeep(device int* color [[buffer(0)]],
                                        constant Params& p [[buffer(1)]],
                                        device const df* orb [[buffer(2)]],
                                        device const float* prref [[buffer(3)]],
                                        constant uint* center [[buffer(4)]],
                                        device uint* hflag [[buffer(5)]],
                                        uint tid [[thread_position_in_grid]]) {
    uint T = tid + uint(p.tOffset);
    if (T >= uint(p.n)) return;
    int x = int(T) % p.H;
    int y = int(T) / p.H;

    fpx epsFx;
    for (int k = 0; k < 8; k++) epsFx.v[k] = center[16 + k];
    df eps = fpx_to_df(epsFx);

    // Pixel offset from the domain center, in the pixel_re/im mapping of the
    // square c±eps domain (re grows with x, im shrinks with y).
    df xr = df{(float)x, 0.0f}, yr = df{(float)y, 0.0f};
    df scaleRe = df_sub(df_mul(df_div(df{2.0f, 0.0f}, df{(float)p.W, 0.0f}), xr),
                        df{1.0f, 0.0f});
    df scaleIm = df_sub(df{1.0f, 0.0f},
                        df_mul(df_div(df{2.0f, 0.0f}, df{(float)p.H, 0.0f}), yr));
    df oRe = df_mul(scaleRe, eps);
    df oIm = df_mul(scaleIm, eps);

    // c_ref = W_0 = orb[2..3]. u = offset / c_ref (complex df division).
    df cr = orb[2], ci = orb[3];
    df m2 = df_add(df_mul(cr, cr), df_mul(ci, ci));
    df uRe = df_div(df_add(df_mul(oRe, cr), df_mul(oIm, ci)), m2);
    df uIm = df_div(df_sub(df_mul(oIm, cr), df_mul(oRe, ci)), m2);

    // dL = Log(1 + u) ≈ u - u^2/2 + u^3/3 (complex, 3-term series).
    df u2Re = df_sub(df_mul(uRe, uRe), df_mul(uIm, uIm));
    df u2Im = df_add(df_mul(uRe, uIm), df_mul(uIm, uRe));
    df u3Re = df_sub(df_mul(u2Re, uRe), df_mul(u2Im, uIm));
    df u3Im = df_add(df_mul(u2Re, uIm), df_mul(u2Im, uRe));
    df dLre = df_add(df_sub(uRe, df_mul(df{0.5f, 0.0f}, u2Re)),
                     df_mul(df{0.33333334f, 0.0f}, u3Re));
    df dLim = df_add(df_sub(uIm, df_mul(df{0.5f, 0.0f}, u2Im)),
                     df_mul(df{0.33333334f, 0.0f}, u3Im));

    float Lr  = orb[0].hi + orb[0].lo;
    float Li  = orb[1].hi + orb[1].lo;
    float dLr = dLre.hi + dLre.lo;
    float dLi = dLim.hi + dLim.lo;
    float dre = oRe.hi + oRe.lo;
    float dim = oIm.hi + oIm.lo;

    // Exact float32 delta iteration — identical to fillColorPalettePerturb
    // (see the block comment above that kernel for the derivation).
    bool handoff = false;
    const float DM2 = PERT_DELTA_MAX * PERT_DELTA_MAX;
    for (int k = 0; k < p.maxIter; k++) {
        df W0r = orb[2 + 2 * k],     W0i = orb[3 + 2 * k];       // W_k
        df W1r = orb[4 + 2 * k],     W1i = orb[5 + 2 * k];       // W_{k+1}
        float w0r = W0r.hi + W0r.lo, w0i = W0i.hi + W0i.lo;
        float w1r = W1r.hi + W1r.lo, w1i = W1i.hi + W1i.lo;
        // eps = W_k * dL + delta * L
        float er = w0r * dLr - w0i * dLi + dre * Lr - dim * Li;
        float ei = w0r * dLi + w0i * dLr + dre * Li + dim * Lr;
        float pre = prref[k] + er;
        // Negated <= tests: NaN trips the handoff too (safe direction).
        if (!(pre <= POW700 - PERT_MARGIN)) { handoff = true; break; }
        if (!(dre * dre + dim * dim <= DM2)) { handoff = true; break; }
        // em1 = exp(eps) - 1
        float mr, mi;
        if (er * er + ei * ei < 0.0625f) {
            // 5th-order series, Horner with real coefficients:
            // em1 = eps * (1 + eps*(1/2 + eps*(1/6 + eps*(1/24 + eps/120))))
            float qr = 1.0f / 120.0f, qi = 0.0f;
            float tr, ti;
            tr = er * qr - ei * qi; ti = er * qi + ei * qr; qr = 1.0f / 24.0f + tr; qi = ti;
            tr = er * qr - ei * qi; ti = er * qi + ei * qr; qr = 1.0f / 6.0f  + tr; qi = ti;
            tr = er * qr - ei * qi; ti = er * qi + ei * qr; qr = 0.5f + tr;          qi = ti;
            tr = er * qr - ei * qi; ti = er * qi + ei * qr; qr = 1.0f + tr;          qi = ti;
            mr = er * qr - ei * qi;
            mi = er * qi + ei * qr;
        } else {
            float t = exp(er);
            mr = t * cos(ei) - 1.0f;
            mi = t * sin(ei);
        }
        // delta_{k+1} = W_{k+1} * em1
        float nr = w1r * mr - w1i * mi;
        float ni = w1r * mi + w1i * mr;
        dre = nr;
        dim = ni;
    }
    if (!handoff) {
        color[tid] = 255;    // completed: provably never escapes (see above)
        hflag[tid] = 0;
        return;
    }
    hflag[tid] = 1;          // fillColorPalettePerturbDeepFix handles it
}

// Per-pixel exact fpx orbit fallback for the pixels fillColorPalettePerturbDeep
// handed off. A DF-style restart from the reference state cannot work here:
// at deep eps the per-pixel Log c correction dL (~eps/|c_ref|) is below the
// df ulp of L_ref, and the pixel's own initial value c_ref+offset is not
// df-representable — both per-pixel quantities vanish, so every handed-off
// pixel would collapse onto a couple of shared orbits (visible banding).
// Instead iterate the pixel's own orbit in 256-bit fixed point from its
// exact c — the same loop as refOrbitDeep, per pixel:
//   c   = c_ref + eps*(2x/W - 1, 1 - 2y/H)   (exact fpx arithmetic)
//   L   = Log c = (0.5*log|c|^2, atan2(c))   (fpx_log / fpx_atan2)
// The escape test is the exact fpx comparison against 700 — the same
// semantics as the DF fallback and the mpmath ground truth. fpx_exp's 1e15
// cap mirrors the df_exp cap the DF design already relies on.
//
// It lives in its own kernel because the Metal compiler service cannot
// compile the fpx transcendentals + orbit loop inside the large parallel
// perturbation kernel (the same class of limitation that split
// refOrbitDeepLref from refOrbitDeep).
kernel void fillColorPalettePerturbDeepFix(device int* color [[buffer(0)]],
                                           constant Params& p [[buffer(1)]],
                                           device const uint* hflag [[buffer(2)]],
                                           constant uint* center [[buffer(3)]],
                                           uint tid [[thread_position_in_grid]]) {
    uint T = tid + uint(p.tOffset);
    if (T >= uint(p.n)) return;
    if (hflag[tid] == 0u) return;               // completed: color already 255
    int x = int(T) % p.H;
    int y = int(T) / p.H;

    fpx epsFx;
    for (int k = 0; k < 8; k++) epsFx.v[k] = center[16 + k];
    fpx cre, cim;
    for (int k = 0; k < 8; k++) {
        cre.v[k] = center[k];
        cim.v[k] = center[8 + k];
    }
    fpx Wf = fpx_from_int64(p.W);
    fpx Hf = fpx_from_int64(p.H);
    fpx fscRe = fpx_div(fpx_from_int64(2 * x - p.W), Wf);
    fpx fscIm = fpx_div(fpx_from_int64(p.H - 2 * y), Hf);
    fpx cRe = fpx_add(cre, fpx_mul(epsFx, fscRe));
    fpx cIm = fpx_add(cim, fpx_mul(epsFx, fscIm));
    fpx fm2 = fpx_add(fpx_mul(cRe, cRe), fpx_mul(cIm, cIm));
    fpx logRe = fpx_mul(FPX_HALF, fpx_log(fm2));
    fpx logIm = fpx_atan2(cIm, cRe);
    fpx curRe = cRe, curIm = cIm;
    int iters = p.maxIter;              // bounded: all passes run (shade 255)
    for (int k = 0; k < p.maxIter; k++) {
        fpx powerRe = fpx_sub(fpx_mul(curRe, logRe), fpx_mul(curIm, logIm));
        fpx powerIm = fpx_add(fpx_mul(curRe, logIm), fpx_mul(curIm, logRe));
        if (fpx_gt(powerRe, FPX_POW700)) { iters = k + 1; break; }
        fpxcis cs = fpx_cis(powerIm);
        fpx e = fpx_exp(powerRe);
        curRe = fpx_mul(e, cs.c);
        curIm = fpx_mul(e, cs.s);
    }
    int shade = (255 * iters) / p.maxIter;
    // color[] is chunk-local: index by tid, not by the absolute T.
    color[tid] = shade;
}

// ============================================================================
// Convergence mode (color.cu): output = color code.
//   0 black (converged)  1 white  2 maroon  3 olive  4 red  5 green
//   6 blue  7 yellow  8 purple  9 orange
// Faithfully replicates color.cu, including the two-iterations-per-pass main
// loop and the extra k-loop whose condition tracks the advancing nextNext
// value against the frozen next value. There is NO (0,0) special case here
// (color.cu has none); a (0,0) pixel produces nan and ends up white, exactly
// as the CUDA original.
// ============================================================================

kernel void fillColorConvergenceDF(device int* color [[buffer(0)]],
                                   constant Params& p [[buffer(1)]],
                                   uint tid [[thread_position_in_grid]]) {
    uint T = tid + uint(p.tOffset);
    if (T >= uint(p.n)) return;
    int x = int(T) % p.H;
    int y = int(T) / p.H;
    df re = pixel_re(p, x, y);
    df im = pixel_im(p, x, y);

    df logRe = df_mul(df{0.5f, 0.0f},
                      df_log(df_add(df_mul(re, re), df_mul(im, im))));
    df logIm = df_atan2(im, re);
    df nextRe = re, nextIm = im;
    df nextNextRe = nextRe, nextNextIm = nextIm;
    df epsilon = df{1.0f, 0.0f};

    int iters = 0;
    bool toggleOverflow = false;
    while (iters < p.maxIter && df_gt(epsilon, p.convRadius) && !toggleOverflow) {
        df powerRe = df_sub(df_mul(nextRe, logRe), df_mul(nextIm, logIm));
        df powerIm = df_add(df_mul(nextRe, logIm), df_mul(nextIm, logRe));
        if (df_gt_c(powerRe, POW700)) toggleOverflow = true;
        cis cs = df_cis(powerIm);
        df e = df_exp(powerRe);
        nextRe = df_mul(e, cs.c);
        nextIm = df_mul(e, cs.s);

        powerRe = df_sub(df_mul(nextRe, logRe), df_mul(nextIm, logIm));
        powerIm = df_add(df_mul(nextRe, logIm), df_mul(nextIm, logRe));
        if (df_gt_c(powerRe, POW700)) toggleOverflow = true;
        cs = df_cis(powerIm);
        e = df_exp(powerRe);
        nextNextRe = df_mul(e, cs.c);
        nextNextIm = df_mul(e, cs.s);

        df dr = df_sub(nextRe, nextNextRe);
        df di = df_sub(nextIm, nextNextIm);
        epsilon = df_sqrt(df_add(df_mul(dr, dr), df_mul(di, di)));
        iters += 1;
    }

    int code;
    if (df_lt(epsilon, p.convRadius)) {
        code = 0;                                        // black
    } else if (iters == p.maxIter) {
        int k = 1;
        while (k < p.maxIter + 1) {
            df dr = df_sub(nextRe, nextNextRe);
            df di = df_sub(nextIm, nextNextIm);
            df dist = df_sqrt(df_add(df_mul(dr, dr), df_mul(di, di)));
            if (!df_gt(dist, p.convRadius)) break;
            df powerRe = df_sub(df_mul(nextNextRe, logRe), df_mul(nextNextIm, logIm));
            df powerIm = df_add(df_mul(nextNextRe, logIm), df_mul(nextNextIm, logRe));
            cis cs = df_cis(powerIm);
            df e = df_exp(powerRe);
            nextNextRe = df_mul(e, cs.c);
            nextNextIm = df_mul(e, cs.s);
            k += 1;
        }
        if (k == p.maxIter) {
            code = 0;                                   // assumed convergence -> black
        } else {
            k = k % 8;
            if (k == 0)      code = 2;                 // maroon
            else if (k == 1) code = 3;                 // olive
            else if (k == 2) code = 4;                 // red
            else if (k == 3) code = 5;                 // green
            else if (k == 4) code = 6;                 // blue
            else if (k == 5) code = 7;                 // yellow
            else if (k == 6) code = 8;                 // purple
            else             code = 9;                 // orange
        }
    } else {
        code = 1;                                       // white
    }
    color[tid] = code;                                   // chunk-local index
}

kernel void fillColorConvergenceF(device int* color [[buffer(0)]],
                                  constant Params& p [[buffer(1)]],
                                  uint tid [[thread_position_in_grid]]) {
    uint T = tid + uint(p.tOffset);
    if (T >= uint(p.n)) return;
    int x = int(T) % p.H;
    int y = int(T) / p.H;
    float re = p.reStart.hi + ((float)x / (float)p.W) * (p.reEnd.hi - p.reStart.hi);
    float im = p.imEnd.hi - ((float)y / (float)p.H) * (p.imEnd.hi - p.imStart.hi);

    float convRadius = p.convRadius.hi;
    float logRe = 0.5f * log(re * re + im * im);
    float logIm = atan2(im, re);
    float nextRe = re, nextIm = im;
    float nextNextRe = nextRe, nextNextIm = nextIm;
    float epsilon = 1.0f;

    int iters = 0;
    bool toggleOverflow = false;
    while (iters < p.maxIter && epsilon > convRadius && !toggleOverflow) {
        float powerRe = nextRe * logRe - nextIm * logIm;
        float powerIm = nextRe * logIm + nextIm * logRe;
        if (powerRe > POW700) toggleOverflow = true;
        float e = fexp_cap(powerRe);
        nextRe = e * cos(powerIm);
        nextIm = e * sin(powerIm);

        powerRe = nextRe * logRe - nextIm * logIm;
        powerIm = nextRe * logIm + nextIm * logRe;
        if (powerRe > POW700) toggleOverflow = true;
        e = fexp_cap(powerRe);
        nextNextRe = e * cos(powerIm);
        nextNextIm = e * sin(powerIm);

        float dr = nextRe - nextNextRe;
        float di = nextIm - nextNextIm;
        epsilon = sqrt(dr * dr + di * di);
        iters += 1;
    }

    int code;
    if (epsilon < convRadius) {
        code = 0;
    } else if (iters == p.maxIter) {
        int k = 1;
        while (k < p.maxIter + 1) {
            float dr = nextRe - nextNextRe;
            float di = nextIm - nextNextIm;
            float dist = sqrt(dr * dr + di * di);
            if (!(dist > convRadius)) break;
            float powerRe = nextNextRe * logRe - nextNextIm * logIm;
            float powerIm = nextNextRe * logIm + nextNextIm * logRe;
            float e = fexp_cap(powerRe);
            nextNextRe = e * cos(powerIm);
            nextNextIm = e * sin(powerIm);
            k += 1;
        }
        if (k == p.maxIter) {
            code = 0;
        } else {
            k = k % 8;
            if (k == 0)      code = 2;
            else if (k == 1) code = 3;
            else if (k == 2) code = 4;
            else if (k == 3) code = 5;
            else if (k == 4) code = 6;
            else if (k == 5) code = 7;
            else if (k == 6) code = 8;
            else             code = 9;
        }
    } else {
        code = 1;
    }
    color[tid] = code;                                   // chunk-local index
}

// ============================================================================
// Self-test: evaluate each DF function at xs[i] with ys[i] as the second
// operand, and write (hi, lo) results back.
// Function encoding: 0 log, 1 exp, 2 cos, 3 sin, 4 atan2, 5 sqrt,
//                    6 div, 7 mul, 8 add.  id = fn * count + i.
// ============================================================================

kernel void selftest(device float* out [[buffer(0)]],
                     constant df* xs [[buffer(1)]],
                     constant df* ys [[buffer(2)]],
                     constant uint& count [[buffer(3)]],
                     uint id [[thread_position_in_grid]]) {
    int cnt = int(count);
    int fn = int(id) / cnt;
    int i = int(id) % cnt;
    df x = xs[i];
    df y = ys[i];
    df r;
    if (fn == 0)      r = df_log(x);
    else if (fn == 1) r = df_exp(x);
    else if (fn == 2) r = df_cis(x).c;
    else if (fn == 3) r = df_cis(x).s;
    else if (fn == 4) r = df_atan2(y, x);
    else if (fn == 5) r = df_sqrt(x);
    else if (fn == 6) r = df_div(x, y);
    else if (fn == 7) r = df_mul(x, y);
    else              r = df_add(x, y);
    out[id * 2] = r.hi;
    out[id * 2 + 1] = r.lo;
}

// Layout check: echo distinctive Params fields back as raw bit patterns so
// the host can verify the Swift and MSL struct layouts agree.
kernel void paramcheck(device uint* out [[buffer(0)]],
                       constant Params& p [[buffer(1)]]) {
    out[0] = as_type<uint>(p.reStart.hi);
    out[1] = as_type<uint>(p.reStart.lo);
    out[2] = as_type<uint>(p.imEnd.hi);
    out[3] = as_type<uint>(p.imEnd.lo);
    out[4] = as_type<uint>(p.convRadius.lo);
    out[5] = uint(p.n);
    out[6] = uint(p.H);
    out[7] = uint(p.W);
    out[8] = uint(p.maxIter);
    out[9] = uint(p.tOffset);
    out[10] = p.centerRe[0];
    out[11] = p.centerRe[7];
    out[12] = p.centerIm[0];
    out[13] = p.centerIm[7];
    out[14] = p.epsRe[0];
    out[15] = p.epsRe[7];
}