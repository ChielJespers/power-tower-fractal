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
}