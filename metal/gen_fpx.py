#!/usr/bin/env python3
"""Generate the fpx (256-bit fixed-point, P=128 fractional bits) assets for
the deep-zoom reference orbit:

  - the constants/series-table block inside metal/Shaders.metal, between the
    markers  BEGIN GENERATED fpx constants / END GENERATED fpx constants
  - metal/fpx_vectors.swift: mpmath ground-truth vectors for the GPU
    `selftestFpx` kernel (host compares limb-exact, within a small ulp budget).

Run from the repo root:  python3 metal/gen_fpx.py
Requires mpmath.
"""
import os
import mpmath as mp
from mpmath import mpf

# Ground truth is evaluated at 200 dps so the exact fpx-rounded operands
# (256-bit integers / 2^128) and their 512-bit products are represented
# without rounding; only the final round-to-fpx carries any error.
mp.mp.dps = 200
P = 128

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHADERS = os.path.join(ROOT, "metal", "Shaders.metal")
VECTORS = os.path.join(ROOT, "metal", "fpx_vectors.swift")

BEGIN = "// ==== BEGIN GENERATED fpx constants (metal/gen_fpx.py — do not edit) ===="
END = "// ==== END GENERATED fpx constants ===="


def to_int(x):
    """Round mpf x to nearest integer (half away from zero), signed 256-bit."""
    return int(mp.nint(x * (2**P)))


def limbs256(n):
    """Two's-complement 256-bit limbs, 8 x 32-bit, LSB first."""
    if n < 0:
        n += 1 << 256
    assert 0 <= n < (1 << 256)
    return [(n >> (32 * i)) & 0xFFFFFFFF for i in range(8)]


def msl_fpx(x):
    n = to_int(x)
    assert -((1 << 255)) <= n < (1 << 255), f"out of fpx range: {x}"
    L = limbs256(n)
    return "fpx{{%s}}" % ",".join("0x%08xu" % v for v in L)


def swift_limbs(n):
    return "[" + ",".join(str(v) for v in limbs256(n)) + "]"


# --------------------------------------------------------------------------
# Constants block
# --------------------------------------------------------------------------
out = []
w = out.append

w("#define FPX_ONE      " + msl_fpx(mpf(1)))
w("#define FPX_HALF     " + msl_fpx(mpf(1) / 2))
w("#define FPX_TWO      " + msl_fpx(mpf(2)))
w("#define FPX_LN2      " + msl_fpx(mp.ln2))
w("#define FPX_INV_LN2  " + msl_fpx(1 / mp.ln2))
w("#define FPX_PI       " + msl_fpx(mp.pi))
w("#define FPX_PI2      " + msl_fpx(mp.pi / 2))
w("#define FPX_TWO_PI   " + msl_fpx(2 * mp.pi))
w("#define FPX_INV_2PI  " + msl_fpx(1 / (2 * mp.pi)))
w("#define FPX_2_OVER_PI " + msl_fpx(2 / mp.pi))
w("#define FPX_TAN_PI8  " + msl_fpx(mp.tan(mp.pi / 8)))
w("#define FPX_PI8      " + msl_fpx(mp.pi / 8))
w("#define FPX_CAP34    " + msl_fpx(mp.log(10**15)))     # df_exp cap argument
w("#define FPX_EXP_MIN  " + msl_fpx(mpf(-87)))           # df_exp underflow floor
w("#define FPX_CAP_1E15 " + msl_fpx(mpf(10)**15))        # capped-exp value
w("#define FPX_POW700   " + msl_fpx(mpf(700)))           # escape threshold
w("")
w("// Series tables (flat 8-limb rows; load with fpxAt).")
w("// exp: Horner in r with FPX_INV_EXP[n] = 1/n! (slot 0 = 1/0! = 1 is the")
w("//      constant term — the series is e^r, not e^r - 1).")
w("constant uint FPX_INV_EXP[31 * 8] = {")
for n in range(0, 31):
    w("    " + ", ".join("0x%08x" % v for v in limbs256(to_int(1 / mpf(mp.factorial(n))))) + ",   // 1/%d!" % n)
w("};")
w("")
w("// cos: Horner with w = r'^2; FPX_INV_COS[k] = (-1)^k/(2k)!  (the sign is")
w("//      baked in — a positive table would be cosh).")
w("constant uint FPX_INV_COS[21 * 8] = {")
for k in range(0, 21):
    val = mpf((-1) ** k) / mp.factorial(2 * k)
    w("    " + ", ".join("0x%08x" % v for v in limbs256(to_int(val))) + ",   // (-1)^%d/(2*%d)!" % (k, k))
w("};")
w("// sin: FPX_INV_SIN[k] = (-1)^k/(2k+1)!")
w("constant uint FPX_INV_SIN[21 * 8] = {")
for k in range(0, 21):
    val = mpf((-1) ** k) / mp.factorial(2 * k + 1)
    w("    " + ", ".join("0x%08x" % v for v in limbs256(to_int(val))) + ",   // (-1)^%d/(2*%d+1)!" % (k, k))
w("};")
w("// atan: FPX_INV_ATAN[k] = 1/(2k+1); the alternating sign comes from")
w("//       Horner with (-w), w = q^2.")
w("constant uint FPX_INV_ATAN[51 * 8] = {")
for k in range(0, 51):
    w("    " + ", ".join("0x%08x" % v for v in limbs256(to_int(1 / mpf(2 * k + 1)))) + ",   // 1/(2*%d+1)" % k)
w("};")

consts = "\n".join(out)

# splice into Shaders.metal between markers (or append section if absent)
src = open(SHADERS).read()
if BEGIN in src and END in src:
    i = src.index(BEGIN)
    j = src.index(END) + len(END)
    src = src[:i] + BEGIN + "\n" + consts + "\n" + END + src[j:]
else:
    raise SystemExit("markers not found in %s — add the fpx section first" % SHADERS)
open(SHADERS, "w").write(src)

# --------------------------------------------------------------------------
# Ground-truth vectors for selftestFpx
#   op codes: 0 add, 1 sub, 2 mul, 3 div, 4 exp, 5 log, 6 atan2(y,x),
#             7 cis_c, 8 cis_s
#
# Ground truth is evaluated by mpmath (200 dps) at the EXACT fpx-rounded
# operands A/2^128, B/2^128 — the same integers the GPU receives — so the
# comparison isolates algorithm error from operand rounding. tol is a per-op
# ulp budget covering the documented error terms of the GPU implementation
# (see the fpx section header in Shaders.metal):
#   add/sub: exact integer ops                          -> 0
#   mul:     half-up rounding, tie direction vs nint    -> 1
#   div:     Newton reciprocal + residual correction    -> 4
#   exp:     k*ln2-rounding amplification e^x*|x|*2^-129, plus ~30 Horner
#            roundings scaled by 2^k                    -> int(e^x*|x|*2)+96;
#            capped/floored: exact constant copy        -> 1
#   log:     e*ln2 rounding with |e| <= |log x|/ln2+1   -> int(|log x|)+32
#   atan2:   series + reduction roundings               -> 64
#   cis:     k*2pi-rounding amplification ~ |x|*2^-129  -> int(|x|/2)+32
# --------------------------------------------------------------------------
OPS = {"add": 0, "sub": 1, "mul": 2, "div": 3, "exp": 4, "log": 5,
       "atan2": 6, "cis_c": 7, "cis_s": 8}

CAP_ARG = mp.log(10**15)          # GPU: FPX_CAP34
CAP_VAL = mpf(10) ** 15           # GPU: FPX_CAP_1E15
FLOOR_ARG = mpf(-87)              # GPU: FPX_EXP_MIN
TWO_P = mpf(2) ** P


def fpx_value(n):
    """Exact real value of the fpx integer n, i.e. n / 2^128."""
    return mp.mpf(n) / TWO_P


def ground_truth(op, a, b):
    """(expected mpf, cap/floor flag) at the exact fpx operands."""
    av = fpx_value(to_int(a))
    bv = fpx_value(to_int(b))
    if op == "add":   return av + bv, None
    if op == "sub":   return av - bv, None
    if op == "mul":   return av * bv, None
    if op == "div":   return av / bv, None
    if op == "exp":
        if to_int(a) > to_int(CAP_ARG):   return CAP_VAL, "capped"
        if to_int(a) < to_int(FLOOR_ARG): return mpf(0), "floored"
        return mp.exp(av), None
    if op == "log":   return mp.log(av), None
    if op == "atan2": return mp.atan2(av, bv), None
    if op == "cis_c": return mp.cos(av), None
    if op == "cis_s": return mp.sin(av), None
    raise ValueError(op)


def ulp_budget(op, a, exp_val, flag):
    if op in ("add", "sub"): return 0
    if op == "mul": return 1
    if op == "div": return 4
    av = fpx_value(to_int(a))
    if op == "exp":
        if flag is not None: return 1
        return int(abs(exp_val) * abs(av) * 2) + 96
    if op == "log":   return int(abs(exp_val)) + 32
    if op == "atan2": return 64
    return int(abs(av) / 2) + 32               # cis_c / cis_s


def check(op, a, b):
    """Assert the preconditions the GPU implementation relies on here."""
    av = fpx_value(to_int(a))
    bv = fpx_value(to_int(b))
    if op == "exp" and av != 0:
        # floor(x/ln2) must be exact: x/ln2 far from an integer tie
        q = av / mp.ln2
        assert abs(q - mp.nint(q)) > mpf(2) ** -60, \
            "exp vector near integer tie for floor(x/ln2): %s" % a
    if op == "div":
        assert abs(bv) >= mpf(2) ** -100, "divisor below float-seed floor"
        assert abs(av / bv) <= mpf(2) ** 127, "quotient out of fpx range"
    if op in ("cis_c", "cis_s"):
        assert abs(av) < mpf(2) ** 64, "cis vector in untested noisy regime"


V = {
    "half": mpf("0.5"), "two": mpf(2), "neg13": mpf("-1.3"),
    "cx": mpf("-0.0805335270615"), "cim": mpf("4.26876074501e-7"),
    "e6": mpf("1e-6"), "one": mpf(1), "neg34": mpf(-34),
    "pi": mp.pi, "pi2": mp.pi / 2, "pi4": mp.pi / 4,
    "e3": mpf("0.001"), "big": mpf("1e30"), "tiny": mpf("1e-30"),
    "num": mpf("12345.6789"), "neg03": mpf("-0.3"), "neg07": mpf("-0.7"),
    "tan8": mp.tan(mp.pi / 8), "e": mp.e, "cap": mp.log(10**15),
    "neg87": mpf(-87), "neg88": mpf(-88), "one6": mpf("1e6"),
    "two19": mpf("524288"),  # 2^19, exact
    "third": mpf(1) / 3,
}

tests = []  # (opname, a, b)


def unary(op, va):
    tests.append((op, va, mpf(0)))


def binary(op, va, vb):
    tests.append((op, va, vb))


# add / sub / mul pairs
pairs = [(V["half"], V["cx"]), (V["two"], V["e6"]), (V["e3"], V["num"]),
         (V["neg03"], V["neg07"]), (V["big"], V["tiny"]), (V["tiny"], V["big"]),
         (V["one"], V["two"]), (V["cx"], V["cim"]), (V["neg34"], V["pi"]),
         (V["two19"], V["third"]), (V["half"], V["half"])]
for a, b in pairs:
    binary("add", a, b)
    binary("sub", a, b)
    binary("mul", a, b)
    binary("sub", b, a)

# div pairs (|a/b| within fpx range, no zero divisor)
divpairs = [(V["half"], V["cx"]), (V["one"], V["two"]), (V["big"], V["one6"]),
            (V["tiny"], V["big"]), (V["num"], V["e6"]), (V["neg03"], V["neg07"]),
            (V["two"], mpf(3)), (V["one"], V["neg34"]),
            (V["cx"], V["one"]), (V["two19"], V["two"])]
for a, b in divpairs:
    binary("div", a, b)

# exp: normal range, over cap (num), at cap, just over cap, underflow
for key in ["half", "two", "neg13", "neg34", "e6", "one", "num"]:
    unary("exp", V[key])               # num is over the cap: capped branch
unary("exp", V["cap"])                 # exactly at cap: uncapped
unary("exp", mp.log(10**15) + mpf("0.001"))   # just over cap -> 1e15
unary("exp", V["neg88"])               # below EXP_MIN -> 0
unary("exp", V["neg87"] + mpf("0.001"))       # just above floor
unary("exp", mpf(0))

# log
for key in ["half", "two", "one", "e6", "big", "tiny", "cx", "pi", "num", "e"]:
    v = V[key]
    if v > 0:
        unary("log", v)
unary("log", V["two19"])               # exact-ish ln(2^19)

# atan2(y, x): all quadrants + axes + extreme ratios
zero = mpf(0)
neg1 = mpf(-1)
ang = [(V["one"], V["one"]), (V["one"], zero), (zero, V["one"]),
       (neg1, V["one"]), (V["one"], neg1), (V["cx"], V["cim"]),
       (zero, neg1), (V["tiny"], V["neg07"]), (V["one"], V["tiny"]),
       (V["neg03"], V["e6"]), (V["pi4"], V["pi4"]), (neg1, neg1)]
for y, x in ang:
    binary("atan2", y, x)

# cis: exact points, mid-range, large reductions
for key in ["half", "neg13", "e6", "one6", "neg03"]:
    v = V[key]
    unary("cis_c", v)
    unary("cis_s", v)
unary("cis_c", mpf(0))
unary("cis_s", mpf(0))
unary("cis_c", V["pi2"])
unary("cis_s", V["pi2"])
unary("cis_c", mp.pi)
unary("cis_s", mp.pi)
unary("cis_c", 2 * mp.pi)
unary("cis_s", 2 * mp.pi)
unary("cis_c", -V["pi2"])
unary("cis_s", -V["pi2"])
unary("cis_c", -V["one6"])
unary("cis_s", -V["one6"])

lines = []
lines.append("// ==== BEGIN GENERATED fpx selftest vectors (metal/gen_fpx.py) ====")
lines.append("// Ground truth: mpmath at 200 dps evaluated at the exact fpx-rounded")
lines.append("// operands; tol = per-op ulp budget (see gen_fpx.py).")
lines.append("struct FPXVector {")
lines.append("    let op: Int32")
lines.append("    let a: [UInt32]")
lines.append("    let b: [UInt32]")
lines.append("    let expected: [UInt32]")
lines.append("    let tol: UInt64          // max |got - expected| in ulps")
lines.append("}")
lines.append("")
lines.append("let fpxTestVectors: [FPXVector] = [")
for op, a, b in tests:
    check(op, a, b)
    exp_val, flag = ground_truth(op, a, b)
    tol = ulp_budget(op, a, exp_val, flag)
    lines.append("    FPXVector(op: %d, a: %s, b: %s, expected: %s, tol: %d),"
                 % (OPS[op], swift_limbs(to_int(a)), swift_limbs(to_int(b)),
                    swift_limbs(to_int(exp_val)), tol))
lines.append("]")
lines.append("// ==== END GENERATED fpx selftest vectors ====")
open(VECTORS, "w").write("\n".join(lines) + "\n")

print(f"spliced constants into {SHADERS}")
print(f"wrote {len(tests)} vectors to {VECTORS}")