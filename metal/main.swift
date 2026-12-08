// ============================================================================
// powertower-metal
//
// Apple Metal port of the CUDA power-tower fractal renderer (main.cu,
// linzoom.cu, color.cu). MSL has no 64-bit floating-point type, so deep-zoom
// precision is emulated on the GPU with a double-float (hi/lo float pair,
// ~48-bit mantissa) — see Shaders.metal. When the domain is coarse enough
// that plain float32 pixel coordinates are unambiguous, the host automatically
// selects plain-float kernels instead (override with --df / --fast).
//
// Commands mirror the three original programs:
//   single    one frame, main.cu defaults          -> output/ZoomSpiral5.png
//   linzoom   zoom-video frames, linzoom.cu defs   -> video6/ZoomSpiral%05d.png
//   color     convergence coloring, color.cu defs  -> ZoomIslesharp.png
//   selftest  verify GPU double-float math vs CPU doubles
//
// Shaders.metal is compiled at runtime (no offline Metal toolchain needed).
// ============================================================================

import Foundation
import Metal
import CoreGraphics
import ImageIO

// ----------------------------------------------------------------------------
// Errors
// ----------------------------------------------------------------------------

struct PTError: Error, CustomStringConvertible {
    let description: String
    init(_ d: String) { description = d }
}

// ----------------------------------------------------------------------------
// Double-float pair — mirrors `struct df` in Shaders.metal.
// ----------------------------------------------------------------------------

struct DFPair {
    var hi: Float
    var lo: Float

    init(hi: Float, lo: Float) { self.hi = hi; self.lo = lo }

    /// Split a host double into a (hi, lo) float pair (hi + lo ~= value).
    init(_ value: Double) {
        let h = Float(value)
        self.hi = h
        self.lo = Float(value - Double(h))
    }
}

/// 8 x UInt32 fixed-point limbs, LSB first — mirrors MSL `uint[8]` (32 bytes,
/// 4-byte aligned). The deep-zoom fpx format: value = integer / 2^128,
/// two's complement over 256 bits.
struct FpxLimbs {
    var l0: UInt32 = 0
    var l1: UInt32 = 0
    var l2: UInt32 = 0
    var l3: UInt32 = 0
    var l4: UInt32 = 0
    var l5: UInt32 = 0
    var l6: UInt32 = 0
    var l7: UInt32 = 0

    init() {}

    init(_ limbs: [UInt32]) {
        precondition(limbs.count == 8, "FpxLimbs needs exactly 8 limbs")
        (l0, l1, l2, l3, l4, l5, l6, l7) =
            (limbs[0], limbs[1], limbs[2], limbs[3], limbs[4], limbs[5], limbs[6], limbs[7])
    }

    var limbs: [UInt32] { [l0, l1, l2, l3, l4, l5, l6, l7] }
}

// Mirrors `struct Params` in Shaders.metal — field order and types must match
// exactly (verified at runtime by `selftest` via the paramcheck kernel).
struct Params {
    var reStart = DFPair(hi: 0, lo: 0)
    var reEnd = DFPair(hi: 0, lo: 0)
    var imStart = DFPair(hi: 0, lo: 0)
    var imEnd = DFPair(hi: 0, lo: 0)
    var convRadius = DFPair(hi: 0, lo: 0)
    var n: Int32 = 0
    var H: Int32 = 0
    var W: Int32 = 0
    var maxIter: Int32 = 0
    var tOffset: Int32 = 0
    var centerRe = FpxLimbs()
    var centerIm = FpxLimbs()
    var epsRe = FpxLimbs()
}

// ----------------------------------------------------------------------------
// Metal renderer
// ----------------------------------------------------------------------------

final class Renderer {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let library: MTLLibrary
    private var pipelineCache: [String: MTLComputePipelineState] = [:]

    let threadgroupDF = 64    // DF kernels are register-heavy
    let threadgroupF = 256

    init(shaderPath: String) throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw PTError("no Metal device found on this system")
        }
        self.device = device
        guard let queue = device.makeCommandQueue() else {
            throw PTError("could not create a Metal command queue")
        }
        self.queue = queue

        let source: String
        do {
            source = try String(contentsOfFile: shaderPath, encoding: .utf8)
        } catch {
            throw PTError("could not read shader source at '\(shaderPath)': \(error)")
        }
        do {
            // mathMode .safe (strict IEEE semantics) is REQUIRED: the default
            // "fast" mode lets the compiler reassociate float arithmetic and
            // algebraically annihilates the TwoSum/TwoProduct error terms,
            // silently degrading every DF operation to plain float32.
            let opts = MTLCompileOptions()
            opts.mathMode = .safe
            self.library = try device.makeLibrary(source: source, options: opts)
        } catch {
            throw PTError("shader compilation failed for '\(shaderPath)':\n\(error)")
        }
    }

    func pipeline(_ name: String) throws -> MTLComputePipelineState {
        if let cached = pipelineCache[name] { return cached }
        guard let function = library.makeFunction(name: name) else {
            throw PTError("kernel '\(name)' not found in the shader library")
        }
        let state = try device.makeComputePipelineState(function: function)
        pipelineCache[name] = state
        return state
    }

    /// Run one compute kernel and wait for completion.
    func dispatch(kernel: String, buffers: [(MTLBuffer, Int)],
                  gridThreads: Int, threadgroup: Int) throws {
        guard gridThreads > 0 else { return }
        let pipe = try pipeline(kernel)
        guard let cmd = queue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            throw PTError("could not create a command encoder")
        }
        enc.setComputePipelineState(pipe)
        for (buf, idx) in buffers { enc.setBuffer(buf, offset: 0, index: idx) }
        let tg = min(threadgroup, pipe.maxTotalThreadsPerThreadgroup)
        enc.dispatchThreads(MTLSize(width: gridThreads, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
        enc.endEncoding()
        let sem = DispatchSemaphore(value: 0)
        cmd.addCompletedHandler { _ in sem.signal() }
        cmd.commit()
        sem.wait()
    }

    /// Render all n pixels, chunked (chunk keeps progress reporting useful and
    /// dispatch sizes sane). Returns one value per pixel index T.
    func render(params: Params, dfKernel: String, fKernel: String,
                useFloat: Bool, chunkProgress: Bool,
                extraBuffers: [(MTLBuffer, Int)] = [],
                postKernel: String? = nil,
                postBuffers: [(MTLBuffer, Int)] = []) throws -> [Int32] {
        let n = Int(params.n)
        var results = [Int32](repeating: 0, count: n)
        var p = params
        let kernelName = useFloat ? fKernel : dfKernel
        let tg = useFloat ? threadgroupF : threadgroupDF
        // Chunking: start at 1M pixels but split small frames into ~16-64
        // chunks so slow renders get progress granularity; if a chunk turns
        // out slow (> 0.5s) shrink subsequent chunks 4x (floor 8K). Per-pixel
        // results are tOffset-deterministic, so chunk boundaries never change
        // the frame — only dispatch count and progress cadence.
        var chunkSize = min(1 << 20, max(1 << 15, n >> 4))
        let minChunk = 1 << 16

        let tAll = Date()
        var chunkStart = tAll
        var t0 = 0
        while t0 < n {
            let count = min(chunkSize, n - t0)
            p.tOffset = Int32(t0)
            let paramBuf = device.makeBuffer(bytes: &p,
                                             length: MemoryLayout<Params>.stride,
                                             options: .storageModeShared)
            let outBuf = device.makeBuffer(length: count * MemoryLayout<Int32>.stride,
                                           options: .storageModeShared)
            guard let paramBuf = paramBuf, let outBuf = outBuf else {
                throw PTError("GPU buffer allocation failed (frame needs \(n * 4) bytes)")
            }
            try dispatch(kernel: kernelName,
                         buffers: [(outBuf, 0), (paramBuf, 1)] + extraBuffers,
                         gridThreads: count, threadgroup: tg)
            // Optional follow-up kernel over the same chunk (e.g. the deep
            // perturbation's exact fpx fix-up for handed-off pixels): same
            // output buffer at index 0, its own operand buffers.
            if let postKernel = postKernel {
                try dispatch(kernel: postKernel,
                             buffers: [(outBuf, 0), (paramBuf, 1)] + postBuffers,
                             gridThreads: count, threadgroup: tg)
            }
            let src = outBuf.contents().assumingMemoryBound(to: Int32.self)
            for i in 0..<count { results[t0 + i] = src[i] }
            let now = Date()
            let chunkDt = now.timeIntervalSince(chunkStart)
            chunkStart = now
            t0 += count
            // Progress only once the render proves slow, so fast renders keep
            // their stdout empty (GUI/web drain it for status lines).
            if chunkProgress && now.timeIntervalSince(tAll) >= 0.5 {
                let pct = 100 * t0 / n
                print("  ... \(pct)%")
                fflush(stdout)
            }
            if chunkDt > 0.5 && chunkSize > minChunk {
                chunkSize = max(minChunk, chunkSize >> 2)
            }
        }
        return results
    }
}

// ----------------------------------------------------------------------------
// Shader source location
// ----------------------------------------------------------------------------

func exeDir() -> String? {
    var buf = [Int8](repeating: 0, count: 4096)
    var len: UInt32 = 4096
    if _NSGetExecutablePath(&buf, &len) == 0 {
        let p = String(cString: buf)
        return (p as NSString).deletingLastPathComponent
    }
    return (CommandLine.arguments[0] as NSString).deletingLastPathComponent
}

func resolveShaderPath(explicit: String?) throws -> String {
    var candidates: [String] = []
    if let e = explicit { candidates.append(e) }
    candidates.append("Shaders.metal")
    if let dir = exeDir() {
        candidates.append((dir as NSString).appendingPathComponent("Shaders.metal"))
        candidates.append((dir as NSString).appendingPathComponent("../Shaders.metal"))
        candidates.append((dir as NSString).appendingPathComponent("../../Shaders.metal"))
    }
    for c in candidates {
        if FileManager.default.fileExists(atPath: c) { return c }
    }
    throw PTError("Shaders.metal not found. Searched:\n  " +
                  candidates.joined(separator: "\n  ") +
                  "\nUse --shaders PATH to point at it explicitly.")
}

// ----------------------------------------------------------------------------
// Palette (exact port of HsvToRgb + palette construction from main.cu)
// ----------------------------------------------------------------------------

func hsvToRgb(_ h: Int, _ s: Int, _ v: Int) -> (Int, Int, Int) {
    if s == 0 { return (v, v, v) }
    let region = h / 43
    let remainder = (h - region * 43) * 6
    let p = (v * (255 - s)) >> 8
    let q = (v * (255 - ((s * remainder) >> 8))) >> 8
    let t = (v * (255 - ((s * (255 - remainder)) >> 8))) >> 8
    switch region {
    case 0: return (v, t, p)
    case 1: return (q, v, p)
    case 2: return (p, v, t)
    case 3: return (p, q, v)
    case 4: return (t, p, v)
    default: return (v, p, q)
    }
}

func buildPalette() -> [(Int, Int, Int)] {
    var palette = [(Int, Int, Int)](repeating: (0, 0, 0), count: 256)
    for i in 0..<255 {
        // col_hsv.v = (i == 255 ? 0 : 255) — always 255 inside the loop, kept
        // for faithfulness to the original.
        let v = (i == 255 ? 0 : 255)
        palette[i] = hsvToRgb(i, 255, v)
    }
    palette[255] = (0, 0, 0)   // black
    return palette
}

// color.cu named colors, indexed by the kernel's output code:
// 0 black, 1 white, 2 maroon, 3 olive, 4 red, 5 green,
// 6 blue, 7 yellow, 8 purple, 9 orange.
let convergenceRGB: [(Int, Int, Int)] = [
    (0, 0, 0),        // 0 black
    (255, 255, 255),  // 1 white
    (128, 0, 0),      // 2 maroon
    (128, 128, 0),    // 3 olive
    (255, 0, 0),      // 4 red
    (0, 255, 0),      // 5 green
    (0, 0, 255),      // 6 blue
    (255, 255, 0),    // 7 yellow
    (127, 0, 255),    // 8 purple
    (255, 128, 0),    // 9 orange
]

// ----------------------------------------------------------------------------
// PNG output (replaces libgd; CGImage row 0 is the top row, matching
// gdImageSetPixel's y-from-top convention used by the CUDA hosts)
// ----------------------------------------------------------------------------

func writePNG(path: String, width: Int, height: Int, rgba: [UInt8]) throws {
    let url = URL(fileURLWithPath: path)
    guard let dest = CGImageDestinationCreateWithURL(url as CFURL,
                                                     "public.png" as CFString, 1, nil) else {
        throw PTError("could not create an image destination for '\(path)'")
    }
    let cs = CGColorSpace(name: CGColorSpace.sRGB)!
    guard let provider = CGDataProvider(data: Data(rgba) as CFData),
          let image = CGImage(width: width, height: height,
                              bitsPerComponent: 8, bitsPerPixel: 32,
                              bytesPerRow: width * 4, space: cs,
                              bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                              provider: provider, decode: nil,
                              shouldInterpolate: false, intent: .defaultIntent) else {
        throw PTError("could not build a CGImage for '\(path)'")
    }
    CGImageDestinationAddImage(dest, image, nil)
    guard CGImageDestinationFinalize(dest) else {
        throw PTError("PNG finalization failed for '\(path)'")
    }
}

// Raw frame output for GUI consumption (the powtowfrac-gui explorer renders
// frames straight into a GPU texture, no PNG encode/decode round trip).
// Format: "PTFR" magic, then three little-endian uint32s — width, height,
// format (0 = RGBA8888, row 0 = top) — then width*height*4 RGBA bytes.
func writeRaw(path: String, width: Int, height: Int, rgba: [UInt8]) throws {
    ensureParentDirectory(ofPath: path)
    guard FileManager.default.createFile(atPath: path, contents: nil) else {
        throw PTError("could not create '\(path)'")
    }
    let fh = try FileHandle(forWritingTo: URL(fileURLWithPath: path))
    defer { try? fh.close() }
    var header = [UInt8]("PTFR".utf8)
    func push(_ v: UInt32) {
        withUnsafeBytes(of: v.littleEndian) { header.append(contentsOf: $0) }
    }
    push(UInt32(width)); push(UInt32(height)); push(0)   // format 0 = RGBA8888
    try fh.write(contentsOf: Data(header))
    try fh.write(contentsOf: Data(rgba))
}

// Write the frame as PNG or raw, depending on --raw. Returns the path used.
func emitFrame(o: Options, template: String, frame: Int, width: Int, height: Int,
               rgba: [UInt8]) throws -> String {
    if let raw = o.raw {
        let path = framePath(template: raw, frame: frame)
        try writeRaw(path: path, width: width, height: height, rgba: rgba)
        return path
    }
    let path = framePath(template: template, frame: frame)
    try writePNG(path: path, width: width, height: height, rgba: rgba)
    return path
}

func ensureParentDirectory(ofPath path: String) {
    let dir = (path as NSString).deletingLastPathComponent
    if !dir.isEmpty && dir != "." {
        try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
    }
}

// ----------------------------------------------------------------------------
// Frame specification + rendering
// ----------------------------------------------------------------------------

struct FrameSpec {
    var width: Int
    var height: Int
    var maxIter: Int
    var reStart: Double
    var reEnd: Double
    var imStart: Double
    var imEnd: Double
    var convRadius: Double = 1e-3
}

enum RenderMode { case palette, convergence }

enum PrecisionMode { case auto, df, fast }

func useFloatFor(_ precisionMode: PrecisionMode, _ spec: FrameSpec) -> Bool {
    switch precisionMode {
    case .auto: return floatIsAdequate(spec)
    case .df:   return false
    case .fast: return true
    }
}

/// Whether perturbation mode is engaged for this frame: requested, palette
/// mode, DF path, and a narrow domain (so |delta_0| stays near PERT_DELTA_MAX
/// even at the frame edges). The reference-orbit validity check happens at
/// render time; an invalid reference falls back to the plain DF kernel.
func perturbActive(_ requested: Bool, mode: RenderMode, spec: FrameSpec,
                   precisionMode: PrecisionMode) -> Bool {
    guard requested, mode == .palette else { return false }
    guard !useFloatFor(precisionMode, spec) else { return false }
    return abs(spec.reEnd - spec.reStart) <= 0.5 && abs(spec.imEnd - spec.imStart) <= 0.5
}

/// Reference orbit + float32 delta iteration. Returns nil when the reference
/// orbit is invalid (escaped or degenerate); the caller then falls back to
/// the plain DF kernel.
func renderPerturbation(renderer: Renderer, params: Params) throws -> [Int32]? {
    let maxIter = Int(params.maxIter)
    guard maxIter > 0 else { return nil }
    let orbCount = 2 + 2 * (maxIter + 1)              // df pairs: L_ref + W_0..W_maxIter
    guard let orbBuf = renderer.device.makeBuffer(
            length: orbCount * MemoryLayout<DFPair>.stride, options: .storageModePrivate),
          let prrefBuf = renderer.device.makeBuffer(
            length: (maxIter + 1) * MemoryLayout<Float>.stride, options: .storageModeShared) else {
        throw PTError("GPU buffer allocation failed (reference orbit needs \(orbCount * 8) bytes)")
    }
    var p = params
    p.tOffset = 0
    guard let paramBuf = renderer.device.makeBuffer(
            bytes: &p, length: MemoryLayout<Params>.stride, options: .storageModeShared) else {
        throw PTError("GPU buffer allocation failed (params)")
    }
    try renderer.dispatch(kernel: "refOrbit",
                          buffers: [(orbBuf, 0), (prrefBuf, 1), (paramBuf, 2)],
                          gridThreads: 1, threadgroup: 1)
    let prref = prrefBuf.contents().assumingMemoryBound(to: Float.self)
    guard prref[maxIter] == 1.0 else {
        print("perturbation: reference orbit escaped or degenerate; using double-float")
        return nil
    }
    return try renderer.render(params: params, dfKernel: "fillColorPalettePerturb",
                               fKernel: "fillColorPaletteF", useFloat: false,
                               chunkProgress: true,
                               extraBuffers: [(orbBuf, 2), (prrefBuf, 3)])
}

/// Deep-zoom inputs: the exact decimal strings for center/epsilon, parsed to
/// fpx limbs on the host so coordinates reach the GPU bit-exact.
struct DeepSpec {
    let centerRe: String
    let centerIm: String
    let eps: String
}

/// Deep-zoom reference orbit + float32 delta iteration. The reference orbit
/// runs in 256-bit fixed point from the exact decimal center (refOrbitDeepLref
/// + refOrbitDeep); the fill kernel builds per-pixel offsets from the fpx
/// epsilon instead of DF pixel coordinates (see fillColorPalettePerturbDeep).
/// Returns nil when the configuration is not deep-perturbable or the
/// reference orbit is invalid; the caller falls back to the plain DF kernel.
func renderPerturbationDeep(renderer: Renderer, params: Params,
                            deep: DeepSpec) throws -> [Int32]? {
    let maxIter = Int(params.maxIter)
    guard maxIter > 0 else { return nil }
    let cReFx = try fpxFromDecimal(deep.centerRe)
    let cImFx = try fpxFromDecimal(deep.centerIm)
    let epsFx = try fpxFromDecimal(deep.eps)

    // Series-validity guard for the dL = Log(1+u) expansion: |u| <=
    // sqrt(2)*eps/|c_ref|, so |c_ref| >= 64*eps keeps the truncation error
    // far below the float32 delta noise floor. fpxToDouble is heuristic-only
    // here — the GPU math never round-trips through it.
    let cMag = hypot(fpxToDouble(cReFx), fpxToDouble(cImFx))
    let epsMag = abs(fpxToDouble(epsFx))
    guard epsMag > 0, cMag >= 64 * epsMag else {
        print("deep perturbation: |center| too small relative to epsilon " +
              "(need |center| >= 64 * epsilon); using double-float")
        return nil
    }

    // center buffer: centerRe[0..7], centerIm[8..15], epsRe[16..23]
    var centerWords = [UInt32](repeating: 0, count: 24)
    for k in 0..<8 {
        centerWords[k] = cReFx.limbs[k]
        centerWords[8 + k] = cImFx.limbs[k]
        centerWords[16 + k] = epsFx.limbs[k]
    }

    let orbCount = 2 + 2 * (maxIter + 1)
    guard let orbBuf = renderer.device.makeBuffer(
            length: orbCount * MemoryLayout<DFPair>.stride, options: .storageModePrivate),
          let prrefBuf = renderer.device.makeBuffer(
            length: (maxIter + 1) * MemoryLayout<Float>.stride, options: .storageModeShared),
          let lrefBuf = renderer.device.makeBuffer(
            length: 16 * MemoryLayout<UInt32>.stride, options: .storageModePrivate),
          let centerBuf = renderer.device.makeBuffer(
            bytes: &centerWords, length: centerWords.count * MemoryLayout<UInt32>.stride,
            options: .storageModeShared) else {
        throw PTError("GPU buffer allocation failed (deep reference orbit)")
    }
    var pRef = params
    pRef.tOffset = 0
    guard let paramBuf = renderer.device.makeBuffer(
            bytes: &pRef, length: MemoryLayout<Params>.stride, options: .storageModeShared) else {
        throw PTError("GPU buffer allocation failed (params)")
    }
    try renderer.dispatch(kernel: "refOrbitDeepLref",
                          buffers: [(orbBuf, 0), (lrefBuf, 1), (centerBuf, 2)],
                          gridThreads: 1, threadgroup: 1)
    try renderer.dispatch(kernel: "refOrbitDeep",
                          buffers: [(orbBuf, 0), (prrefBuf, 1), (paramBuf, 2),
                                    (centerBuf, 3), (lrefBuf, 4)],
                          gridThreads: 1, threadgroup: 1)
    let prref = prrefBuf.contents().assumingMemoryBound(to: Float.self)
    guard prref[maxIter] == 1.0 else {
        print("deep perturbation: reference orbit escaped or degenerate; " +
              "using double-float")
        return nil
    }

    var p = params
    p.centerRe = cReFx
    p.centerIm = cImFx
    p.epsRe = epsFx
    // Per-pixel handoff flags: the perturbation kernel marks handed-off
    // pixels; fillColorPalettePerturbDeepFix then iterates their exact fpx
    // orbits (a DF-style restart loses the per-pixel dL/offset at deep eps).
    let pixelCount = Int(params.n)
    guard let hflagBuf = renderer.device.makeBuffer(
            length: pixelCount * MemoryLayout<UInt32>.stride,
            options: .storageModePrivate) else {
        throw PTError("GPU buffer allocation failed (deep handoff flags)")
    }
    return try renderer.render(params: p, dfKernel: "fillColorPalettePerturbDeep",
                               fKernel: "fillColorPaletteF", useFloat: false,
                               chunkProgress: true,
                               extraBuffers: [(orbBuf, 2), (prrefBuf, 3),
                                              (centerBuf, 4), (hflagBuf, 5)],
                               postKernel: "fillColorPalettePerturbDeepFix",
                               postBuffers: [(hflagBuf, 2), (centerBuf, 3)])
}

/// Heuristic: plain float32 is adequate when the pixel step is comfortably
/// larger than the float32 resolution at the domain's coordinate scale
/// (adjacent pixel coordinates stay distinct). Empirically validated:
/// adequate for color.cu / README spiral defaults, inadequate for the
/// deep-zoom defaults of main.cu / linzoom.cu.
func floatIsAdequate(_ spec: FrameSpec) -> Bool {
    let stepRe = abs((spec.reEnd - spec.reStart) / Double(spec.width))
    let stepIm = abs((spec.imEnd - spec.imStart) / Double(spec.height))
    let scale = max(max(abs(spec.reStart), abs(spec.reEnd)),
                    max(abs(spec.imStart), abs(spec.imEnd)))
    let effective = max(scale, 0x1p-20)
    return min(stepRe, stepIm) >= effective * 0x1p-21
}

func renderImage(renderer: Renderer, mode: RenderMode, spec: FrameSpec,
                 precisionMode: PrecisionMode, perturb: Bool = false,
                 deep: DeepSpec? = nil) throws -> [UInt8] {
    let useFloat = useFloatFor(precisionMode, spec)

    var p = Params()
    p.reStart = DFPair(spec.reStart)
    p.reEnd = DFPair(spec.reEnd)
    p.imStart = DFPair(spec.imStart)
    p.imEnd = DFPair(spec.imEnd)
    p.convRadius = DFPair(spec.convRadius)
    p.n = Int32(spec.width * spec.height)
    p.H = Int32(spec.height)
    p.W = Int32(spec.width)
    p.maxIter = Int32(spec.maxIter)

    let (dfKernel, fKernel) = mode == .palette
        ? ("fillColorPaletteDF", "fillColorPaletteF")
        : ("fillColorConvergenceDF", "fillColorConvergenceF")

    let values: [Int32]
    if let deep, mode == .palette,
       let dv = try renderPerturbationDeep(renderer: renderer, params: p, deep: deep) {
        values = dv
    } else if perturbActive(perturb, mode: mode, spec: spec, precisionMode: precisionMode),
       let pv = try renderPerturbation(renderer: renderer, params: p) {
        values = pv
    } else {
        values = try renderer.render(params: p, dfKernel: dfKernel, fKernel: fKernel,
                                     useFloat: useFloat,
                                     chunkProgress: true)
    }

    let W = spec.width, H = spec.height
    var rgba = [UInt8](repeating: 0, count: W * H * 4)
    let palette = buildPalette()

    for T in 0..<values.count {
        // Faithful to the CUDA hosts: x = T % H, y = T / H (the x = T % H
        // indexing is a latent quirk of the originals; it only matters for
        // non-square domains, and out-of-range pixels are clipped exactly as
        // gdImageSetPixel would).
        let x = T % H
        let y = T / H
        if x >= W || y >= H { continue }
        var rgb: (Int, Int, Int)
        switch mode {
        case .palette:
            let shade = Int(values[T])
            rgb = shade < 255 ? palette[shade] : (0, 0, 0)
        case .convergence:
            let code = Int(values[T])
            rgb = (code >= 0 && code < convergenceRGB.count) ? convergenceRGB[code] : (0, 0, 0)
        }
        let idx = (y * W + x) * 4
        rgba[idx] = UInt8(rgb.0)
        rgba[idx + 1] = UInt8(rgb.1)
        rgba[idx + 2] = UInt8(rgb.2)
        rgba[idx + 3] = 255
    }
    return rgba
}

func kernelTag(_ spec: FrameSpec, _ precisionMode: PrecisionMode,
               perturb: Bool = false, mode: RenderMode = .palette,
               deep: Bool = false) -> String {
    if deep, mode == .palette {
        // Deep zoom: fpx reference orbit + offset-based float32 deltas. An
        // invalid reference or a too-small center falls back to DF at render
        // time (renderPerturbationDeep prints a note when that happens).
        return "deep perturbation (fpx reference orbit, float32 deltas)"
    }
    if perturbActive(perturb, mode: mode, spec: spec, precisionMode: precisionMode) {
        // Planned kernel; an invalid reference orbit falls back to DF at
        // render time (renderPerturbation prints a note when that happens).
        return "perturbation (float32 delta vs DF reference)"
    }
    return useFloatFor(precisionMode, spec) ? "float32" : "double-float"
}

// Output template handling: the CUDA programs sprintf an iteration number into
// a %d-style template. If the template contains no format spec, use as-is.
func framePath(template: String, frame: Int) -> String {
    if template.contains("%") {
        return String(format: template, frame)
    }
    return template
}

// pngHeight, faithful to the C hosts: int truncation of
// pngWidth * (imEnd - imStart) / (reEnd - reStart).
func frameHeight(width: Int, reStart: Double, reEnd: Double,
                 imStart: Double, imEnd: Double) -> Int {
    return Int(Double(width) * (imEnd - imStart) / (reEnd - reStart))
}

// ----------------------------------------------------------------------------
// Commands
// ----------------------------------------------------------------------------

func cmdSingle(o: Options) throws -> Int32 {
    let sharpness = o.sharpness ?? 4000
    let maxIter = o.maxIter ?? 10000
    let cRe = o.centerRe ?? -0.0805335270615
    let cIm = o.centerIm ?? 0.000000426876074501
    let eps = o.epsilon ?? 0.00000125107482035
    let frame = o.frame ?? 5
    let template = o.out ?? "output/ZoomSpiral%d.png"

    // Deep mode: exact decimal strings for the fpx reference. The domain is
    // the square c±eps by construction, so the height is the width regardless
    // of what the Double arithmetic below does to the extents — at eps below
    // the Double resolution of the center, c±eps collapses onto c there (the
    // GPU path never sees those coordinates; only the DF fallback would, and
    // it prints a note when the deep reference is unusable anyway).
    let deepSpec = o.deep ? DeepSpec(
        centerRe: o.centerReStr ?? "-0.0805335270615",
        centerIm: o.centerImStr ?? "0.000000426876074501",
        eps: o.epsilonStr ?? "0.00000125107482035") : nil

    let reStart = cRe - eps, reEnd = cRe + eps
    let imStart = cIm - eps, imEnd = cIm + eps
    guard sharpness > 0, maxIter > 0 else { throw PTError("sharpness and max-iter must be positive") }
    let height = deepSpec != nil ? sharpness
        : frameHeight(width: sharpness, reStart: reStart, reEnd: reEnd,
                      imStart: imStart, imEnd: imEnd)
    guard height > 0 else { throw PTError("degenerate domain: image height computed as 0") }
    guard Int64(sharpness) * Int64(height) <= Int64(Int32.max) else {
        throw PTError("image too large (exceeds 2^31-1 pixels)")
    }

    let spec = FrameSpec(width: sharpness, height: height, maxIter: maxIter,
                         reStart: reStart, reEnd: reEnd, imStart: imStart, imEnd: imEnd)
    print("width: \(sharpness)")
    print("height: \(height)")
    print("kernel: \(kernelTag(spec, o.precisionMode, perturb: o.perturb, deep: o.deep))")

    let renderer = try Renderer(shaderPath: try resolveShaderPath(explicit: o.shaders))
    let t0 = Date()
    let rgba = try renderImage(renderer: renderer, mode: .palette, spec: spec,
                               precisionMode: o.precisionMode, perturb: o.perturb,
                               deep: deepSpec)
    let dt = Date().timeIntervalSince(t0)

    let path = try emitFrame(o: o, template: template, frame: frame,
                             width: sharpness, height: height, rgba: rgba)
    print("Creating output file '\(path)' (\(String(format: "%.2f", dt))s)")
    return 0
}

func cmdLinzoom(o: Options) throws -> Int32 {
    let sharpness = o.sharpness ?? 1000
    let maxIter = o.maxIter ?? 150
    let cRe = o.centerRe ?? -1
    let cIm = o.centerIm ?? 0
    let eps1 = o.epsilon1 ?? 3
    let epsN = o.epsilonN ?? 0.000000001
    let frames = o.frames ?? 1000
    let template = o.out ?? "video6/ZoomSpiral%05d.png"

    guard sharpness > 0, maxIter > 0, frames > 0 else {
        throw PTError("sharpness, max-iter and frames must be positive")
    }
    let dN = Double(frames)
    let renderer = try Renderer(shaderPath: try resolveShaderPath(explicit: o.shaders))

    let range: [Int]
    if let only = o.frame {
        guard only >= 1, only <= frames else {
            throw PTError("--frame \(only) out of range (1...\(frames))")
        }
        range = [only]
    } else {
        range = Array(1...frames)
    }

    ensureParentDirectory(ofPath: framePath(template: template, frame: range[0]))

    for i in range {
        // linzoom.cu: epsilon = pow((iteration - N) / (1 - N), 8) * (eps1 - epsN) + epsN
        let epsilon = pow((Double(i) - dN) / (1 - dN), 8) * (eps1 - epsN) + epsN
        let reStart = cRe - epsilon, reEnd = cRe + epsilon
        let imStart = cIm - epsilon, imEnd = cIm + epsilon
        let height = frameHeight(width: sharpness, reStart: reStart, reEnd: reEnd,
                                 imStart: imStart, imEnd: imEnd)
        guard height > 0 else {
            throw PTError("degenerate domain at frame \(i): image height computed as 0")
        }
        let spec = FrameSpec(width: sharpness, height: height, maxIter: maxIter,
                             reStart: reStart, reEnd: reEnd, imStart: imStart, imEnd: imEnd)

        let t0 = Date()
        let rgba = try renderImage(renderer: renderer, mode: .palette, spec: spec,
                                   precisionMode: o.precisionMode, perturb: o.perturb)
        let dt = Date().timeIntervalSince(t0)

        let path = try emitFrame(o: o, template: template, frame: i,
                                 width: sharpness, height: height, rgba: rgba)
        print(String(format: "frame %d/%d  eps=%.6e  %dx%d  %.2fs  [%@]  -> %@",
                     i, frames, epsilon, sharpness, height, dt,
                     kernelTag(spec, o.precisionMode, perturb: o.perturb), path))
        fflush(stdout)
    }
    return 0
}

func cmdColor(o: Options) throws -> Int32 {
    let sharpness = o.sharpness ?? 2000
    let maxIter = o.maxIter ?? 20000
    let precision = o.precision ?? 3
    let domain = o.domain ?? [-0.193, -0.183, 0.23, 0.24]
    let template = o.out ?? "ZoomIslesharp.png"

    guard sharpness > 0, maxIter > 0 else { throw PTError("sharpness and max-iter must be positive") }
    guard domain.count == 4 else { throw PTError("--domain expects 4 values: reStart reEnd imStart imEnd") }
    let (reStart, reEnd, imStart, imEnd) = (domain[0], domain[1], domain[2], domain[3])
    let height = frameHeight(width: sharpness, reStart: reStart, reEnd: reEnd,
                             imStart: imStart, imEnd: imEnd)
    guard height > 0 else { throw PTError("degenerate domain: image height computed as 0") }
    guard Int64(sharpness) * Int64(height) <= Int64(Int32.max) else {
        throw PTError("image too large (exceeds 2^31-1 pixels)")
    }

    let spec = FrameSpec(width: sharpness, height: height, maxIter: maxIter,
                         reStart: reStart, reEnd: reEnd, imStart: imStart, imEnd: imEnd,
                         convRadius: pow(10.0, -Double(precision)))
    print("width: \(sharpness)")
    print("height: \(height)")
    print("kernel: \(kernelTag(spec, o.precisionMode))")

    let renderer = try Renderer(shaderPath: try resolveShaderPath(explicit: o.shaders))
    let t0 = Date()
    let rgba = try renderImage(renderer: renderer, mode: .convergence, spec: spec,
                               precisionMode: o.precisionMode)
    let dt = Date().timeIntervalSince(t0)

    let path = try emitFrame(o: o, template: template, frame: 0,
                             width: sharpness, height: height, rgba: rgba)
    print("Creating output file '\(path)' (\(String(format: "%.2f", dt))s)")
    return 0
}

// ----------------------------------------------------------------------------
// Exact decimal -> fpx parsing (deep zoom)
// ----------------------------------------------------------------------------

/// Minimal little-endian bignum ([UInt64] limbs), non-negative, for exact
/// decimal parsing. Only the ops fpxFromDecimal needs.
struct Bignum {
    var w: [UInt64] = [0]

    init() {}

    var isZero: Bool { w.count == 1 && w[0] == 0 }

    /// w = w * m + d (m, d small; the carry stays below 2^64)
    mutating func mulAdd(_ m: UInt64, _ d: UInt64) {
        var carry = d
        for i in 0..<w.count {
            // multipliedFullWidth returns (high, low) — note the order!
            let (hi, lo) = w[i].multipliedFullWidth(by: m)
            let (s, o) = lo.addingReportingOverflow(carry)
            w[i] = s
            carry = hi + (o ? 1 : 0)
        }
        if carry != 0 { w.append(carry) }
    }

    static func pow10(_ k: Int) -> Bignum {
        var r = Bignum()
        r.w = [1]
        for _ in 0..<k { r.mulAdd(10, 0) }
        return r
    }

    mutating func shl(_ bits: Int) {
        guard bits > 0, !isZero else { return }
        let lw = bits >> 6, bw = bits & 63
        var out = [UInt64](repeating: 0, count: w.count + lw + 1)
        if bw == 0 {
            for i in 0..<w.count { out[i + lw] = w[i] }
        } else {
            var carry: UInt64 = 0
            for i in 0..<w.count {
                out[i + lw] = (w[i] << bw) | carry
                carry = w[i] >> (64 - bw)
            }
            out[w.count + lw] = carry
        }
        while out.count > 1 && out.last == 0 { out.removeLast() }
        w = out
    }

    /// Position of the top set bit plus one (0 for zero).
    var bitLength: Int {
        guard let top = w.last, top != 0 else { return 0 }
        return (w.count - 1) * 64 + (64 - top.leadingZeroBitCount)
    }

    func cmp(_ o: Bignum) -> Int {
        var a = w, b = o.w
        while a.count > 1 && a.last == 0 { a.removeLast() }
        while b.count > 1 && b.last == 0 { b.removeLast() }
        if a.count != b.count { return a.count < b.count ? -1 : 1 }
        for i in stride(from: a.count - 1, through: 0, by: -1) {
            if a[i] != b[i] { return a[i] < b[i] ? -1 : 1 }
        }
        return 0
    }

    /// self -= o (requires self >= o)
    mutating func sub(_ o: Bignum) {
        if w.count < o.w.count {
            w.append(contentsOf: [UInt64](repeating: 0, count: o.w.count - w.count))
        }
        var borrow: UInt64 = 0
        for i in 0..<w.count {
            let b = i < o.w.count ? o.w[i] : 0
            let (d1, o1) = w[i].subtractingReportingOverflow(b)
            let (d2, o2) = d1.subtractingReportingOverflow(borrow)
            w[i] = d2
            borrow = (o1 || o2) ? 1 : 0
        }
        while w.count > 1 && w.last == 0 { w.removeLast() }
    }

    mutating func addOne() {
        var i = 0, carry: UInt64 = 1
        while carry != 0 {
            if i == w.count { w.append(0) }
            let (s, o) = w[i].addingReportingOverflow(carry)
            w[i] = s
            carry = o ? 1 : 0
            i += 1
        }
    }

    /// round(self / o), half-up on the remainder (o > 0). Bitwise long
    /// division: one quotient bit per pass, remainder kept < o.
    static func divRound(_ n: Bignum, _ d: Bignum) -> Bignum {
        precondition(!d.isZero)
        let nb = n.bitLength
        var q = Bignum()
        q.w = [UInt64](repeating: 0, count: (nb >> 6) + 1)
        var rem = Bignum()
        for i in stride(from: nb - 1, through: 0, by: -1) {
            rem.shl(1)
            if (n.w[i >> 6] >> UInt64(i & 63)) & 1 != 0 { rem.w[0] |= 1 }
            if rem.cmp(d) >= 0 {
                rem.sub(d)
                q.w[i >> 6] |= 1 << UInt64(i & 63)
            }
        }
        var r2 = rem            // rem < d; round up iff 2*rem >= d
        r2.shl(1)
        if r2.cmp(d) >= 0 { q.addOne() }
        return q
    }
}

/// Parse an exact decimal string — [sign] digits [. digits] [e[sign]digits] —
/// into a 256-bit fpx value (value * 2^128, round to nearest, half-up on the
/// magnitude; an exact tie is impossible for <= 128 fractional digits, and
/// beyond that the parse is still well-defined). Throws on malformed input or
/// |value| >= 2^127 (outside the fpx range).
func fpxFromDecimal(_ text: String) throws -> FpxLimbs {
    func fail(_ why: String) -> PTError {
        PTError("bad decimal \"\(text)\": \(why)")
    }
    func isDigit(_ ch: Character) -> Bool { ch >= "0" && ch <= "9" }

    var s = text.trimmingCharacters(in: .whitespaces)
    var neg = false
    if let f = s.first, f == "+" || f == "-" { neg = f == "-"; s = String(s.dropFirst()) }

    var intDigits = "", fracDigits = ""
    var inFrac = false, seenDot = false
    var exp = 0
    var i = s.startIndex
    var done = false
    while !done && i < s.endIndex {
        let ch = s[i]
        if ch == "." {
            if seenDot { throw fail("second decimal point") }
            seenDot = true
            inFrac = true
        } else if ch == "e" || ch == "E" {
            let expText = String(s[s.index(after: i)...])
            var es = expText, eneg = false
            if let f = es.first, f == "+" || f == "-" { eneg = f == "-"; es = String(es.dropFirst()) }
            guard !es.isEmpty, es.allSatisfy(isDigit), let e = Int(es), e <= 1000 else {
                throw fail("bad exponent \"\(expText)\"")
            }
            exp = eneg ? -e : e
            done = true
        } else if isDigit(ch) {
            if inFrac { fracDigits.append(ch) } else { intDigits.append(ch) }
        } else {
            throw fail("unexpected character '\(ch)'")
        }
        i = s.index(after: i)
    }
    guard !intDigits.isEmpty || !fracDigits.isEmpty else { throw fail("no digits") }

    var n = Bignum()
    for ch in intDigits + fracDigits {
        n.mulAdd(10, UInt64(ch.wholeNumberValue!))
    }
    n.shl(128)
    let e = exp - fracDigits.count
    var q: Bignum
    if e >= 0 {
        q = n
        for _ in 0..<e { q.mulAdd(10, 0) }
    } else {
        q = Bignum.divRound(n, Bignum.pow10(-e))
    }
    guard q.bitLength <= 255 else {
        throw fail("value outside fpx range (|v| < 2^127 required)")
    }

    // q.w can carry high zero words: divRound allocates the quotient sized
    // by the *pre-division* bit length (digits << 128 is huge for long
    // decimals), so the significant words sit at the bottom. Trim before
    // packing — with 5+ words the old loop indexed limbs out of bounds.
    var qw = q.w
    while qw.count > 1 && qw.last == 0 { qw.removeLast() }
    var limbs = [UInt32](repeating: 0, count: 8)
    for (wi, word) in qw.enumerated() where wi < 8 {
        limbs[2 * wi] = UInt32(truncatingIfNeeded: word)
        limbs[2 * wi + 1] = UInt32(truncatingIfNeeded: word >> 32)
    }
    if neg && !q.isZero {
        var carry: UInt32 = 1
        for j in 0..<8 {
            let (s1, o1) = (~limbs[j]).addingReportingOverflow(carry)
            limbs[j] = s1
            carry = o1 ? 1 : 0
        }
        // carry out of limb 7 would mean q == 2^255 — excluded above
    }
    return FpxLimbs(limbs)
}

/// fpx -> Double (~16 significant digits; for display and heuristics only —
/// deep-zoom math never round-trips through a Double).
func fpxToDouble(_ f: FpxLimbs) -> Double {
    // Display/heuristic conversion (~16 significant digits; deep-zoom math
    // never round-trips through a Double). Negate to the magnitude first, so
    // the two 128-bit halves convert without signed-cancellation loss.
    var m = f.limbs
    var neg = false
    if m[7] & 0x8000_0000 != 0 {
        neg = true
        var carry: UInt32 = 1
        for i in 0..<8 {
            let (s, o) = (~m[i]).addingReportingOverflow(carry)
            m[i] = s
            carry = o ? 1 : 0
        }
    }
    // Exact binary literals: 2^32, 2^64, 2^96, 2^128.
    let p32 = 4_294_967_296.0, p64 = 18_446_744_073_709_551_616.0
    let p96 = 79_228_162_514_264_337_593_543_950_336.0
    let p128 = 340_282_366_920_938_463_463_374_607_431_768_211_456.0
    // magnitude = hi128 * 2^128 + lo128; value = hi128 + lo128 / 2^128
    let hiLo = UInt64(m[4]) | (UInt64(m[5]) << 32)
    let hiHi = UInt64(m[6]) | (UInt64(m[7]) << 32)
    var d = Double(hiHi) * p64 + Double(hiLo)
    d += Double(m[3]) / p32 + Double(m[2]) / p64
    d += Double(m[1]) / p96 + Double(m[0]) / p128
    return neg ? -d : d
}

// ----------------------------------------------------------------------------
// Self-test: GPU double-float math vs CPU doubles, plus Params layout check.
// ----------------------------------------------------------------------------

// |g - e| of two 256-bit fixed-point limb vectors (8 x UInt32, LSB first),
// as a UInt64 count of ulps; saturates at UInt64.max above 2^64 ulps.
func fpxULPs(_ g: [UInt32], _ e: [UInt32]) -> UInt64 {
    var d = [UInt32](repeating: 0, count: 8)
    var borrow = UInt32(0)
    for i in 0..<8 {
        let (s1, o1) = g[i].subtractingReportingOverflow(e[i])
        let (s2, o2) = s1.subtractingReportingOverflow(borrow)
        d[i] = s2
        borrow = (o1 || o2) ? 1 : 0
    }
    if d[7] & 0x80000000 != 0 {           // true difference negative: negate
        var carry = UInt32(1)
        for i in 0..<8 {
            let (s1, o1) = (~d[i]).addingReportingOverflow(carry)
            d[i] = s1
            carry = o1 ? 1 : 0
        }
    }
    for i in 2..<8 where d[i] != 0 { return UInt64.max }
    return (UInt64(d[1]) << 32) | UInt64(d[0])
}

/// Selftest section 6: run refOrbit and refOrbitDeep over the same shallow
/// domain and compare orb/prref. Kept out of line so a Metal failure here is
/// recorded as an issue instead of aborting the run.
func runRefOrbitDeepCrossCheck(renderer: Renderer, issues: inout [String]) throws {
    let before = issues.count
    let maxIter = 64
    var p = Params()
    let cRe = -0.0805335270615, cIm = 0.000000426876074501
    let eps = 1e-3
    p.reStart = DFPair(cRe - eps); p.reEnd = DFPair(cRe + eps)
    p.imStart = DFPair(cIm - eps); p.imEnd = DFPair(cIm + eps)
    p.convRadius = DFPair(1e-3)
    p.n = 64 * 64; p.H = 64; p.W = 64
    p.maxIter = Int32(maxIter); p.tOffset = 0
    p.centerRe = try fpxFromDecimal("-0.0805335270615")
    p.centerIm = try fpxFromDecimal("0.000000426876074501")

    let orbCount = 2 + 2 * (maxIter + 1)
    // The deep reference is two kernels (see the shader comment: merged
    // formulations crash MTLCompilerService). Both take the center limbs via
    // a dedicated buffer; refOrbitDeepLref also emits the L_ref limbs that
    // refOrbitDeep consumes. Layout matches the fill kernel: centerRe[0..7],
    // centerIm[8..15], epsRe[16..23] (eps unused by these two, sent anyway).
    var centerWords = [UInt32](repeating: 0, count: 24)
    for k in 0..<8 {
        centerWords[k] = p.centerRe.limbs[k]
        centerWords[8 + k] = p.centerIm.limbs[k]
        centerWords[16 + k] = p.epsRe.limbs[k]
    }
    guard let orbA = renderer.device.makeBuffer(
              length: orbCount * MemoryLayout<DFPair>.stride, options: .storageModePrivate),
          let orbB = renderer.device.makeBuffer(
              length: orbCount * MemoryLayout<DFPair>.stride, options: .storageModePrivate),
          let prA = renderer.device.makeBuffer(
              length: (maxIter + 1) * MemoryLayout<Float>.stride, options: .storageModeShared),
          let prB = renderer.device.makeBuffer(
              length: (maxIter + 1) * MemoryLayout<Float>.stride, options: .storageModeShared),
          let cbuf = renderer.device.makeBuffer(
              bytes: &centerWords, length: centerWords.count * MemoryLayout<UInt32>.stride,
              options: .storageModeShared),
          let lrefBuf = renderer.device.makeBuffer(
              length: 16 * MemoryLayout<UInt32>.stride, options: .storageModePrivate),
          let pbuf = renderer.device.makeBuffer(
              bytes: &p, length: MemoryLayout<Params>.stride, options: .storageModeShared) else {
        throw PTError("buffer allocation failed in selftest (refOrbitDeep)")
    }
    try renderer.dispatch(kernel: "refOrbit",
                          buffers: [(orbA, 0), (prA, 1), (pbuf, 2)],
                          gridThreads: 1, threadgroup: 1)
    try renderer.dispatch(kernel: "refOrbitDeepLref",
                          buffers: [(orbB, 0), (lrefBuf, 1), (cbuf, 2)],
                          gridThreads: 1, threadgroup: 1)
    try renderer.dispatch(kernel: "refOrbitDeep",
                          buffers: [(orbB, 0), (prB, 1), (pbuf, 2), (cbuf, 3), (lrefBuf, 4)],
                          gridThreads: 1, threadgroup: 1)
    let dfA = orbA.contents().assumingMemoryBound(to: DFPair.self)
    let dfB = orbB.contents().assumingMemoryBound(to: DFPair.self)
    let prfA = prA.contents().assumingMemoryBound(to: Float.self)
    let prfB = prB.contents().assumingMemoryBound(to: Float.self)

    if prfA[maxIter] != 1.0 || prfB[maxIter] != 1.0 {
        issues.append("refOrbitDeep cross-check: reference invalid " +
                      "(df flag \(prfA[maxIter]), deep flag \(prfB[maxIter]))")
        return
    }
    // Max relative divergence, split by output precision. The orb pairs are
    // double-float: DF-vs-fpx computation error is ~1e-14, so 1e-12 is a real
    // fidelity check. prref is float32: the two paths round slightly different
    // intermediate values, so a 1-ulp rounding-boundary difference (~1.2e-7)
    // is expected and harmless (prref only feeds the perturbation guards);
    // allow 4 ulps.
    var maxOrb = 0.0
    var maxPr = 0.0
    for j in 0..<orbCount {
        let d = abs((Double(dfA[j].hi) + Double(dfA[j].lo)) -
                    (Double(dfB[j].hi) + Double(dfB[j].lo))) /
                max(1.0, abs(Double(dfA[j].hi) + Double(dfA[j].lo)))
        maxOrb = max(maxOrb, d)
    }
    for k in 0..<maxIter {
        let d = abs(Double(prfA[k]) - Double(prfB[k])) / max(1.0, abs(Double(prfA[k])))
        maxPr = max(maxPr, d)
    }
    let orbTol = 1e-12
    let prTol = 4.0 * Double(Float.ulpOfOne)
    if maxOrb > orbTol {
        issues.append("refOrbitDeep cross-check: orb rel diff \(maxOrb) exceeds \(orbTol)")
    }
    if maxPr > prTol {
        issues.append("refOrbitDeep cross-check: prref rel diff \(maxPr) exceeds \(prTol)")
    }
    print("refOrbitDeep cross-check: orb \(maxOrb), prref \(maxPr) " +
          "(\(issues.count == before ? "OK" : "FAIL"))")
}

func runSelftest(o: Options) throws -> Int32 {
    let renderer = try Renderer(shaderPath: try resolveShaderPath(explicit: o.shaders))
    var issues: [String] = []

    // ---- 1. Params struct layout (Swift <-> MSL) ----
    do {
        var p = Params()
        p.reStart = DFPair(hi: 1.5, lo: -2.25)
        p.reEnd = DFPair(hi: 2.5, lo: -1.5)
        p.imStart = DFPair(hi: -0.75, lo: 0.125)
        p.imEnd = DFPair(hi: -3.125, lo: 0.375)
        p.convRadius = DFPair(hi: 0.001, lo: 0.0)
        p.n = 12345; p.H = 678; p.W = 91011; p.maxIter = 20000; p.tOffset = 7
        p.centerRe = FpxLimbs([1, 2, 3, 4, 5, 6, 7, 8])
        p.centerIm = FpxLimbs([0xDEADBEEF, 0, 0, 0, 0, 0, 0, 0x12345678])
        p.epsRe = FpxLimbs([0xFFFF_FFFF, 0, 0, 0, 0, 0, 0, 0x7FFF_FFFF])

        let expected: [UInt32] = [
            p.reStart.hi.bitPattern, p.reStart.lo.bitPattern,
            p.imEnd.hi.bitPattern, p.imEnd.lo.bitPattern,
            p.convRadius.lo.bitPattern,
            UInt32(bitPattern: p.n), UInt32(bitPattern: p.H),
            UInt32(bitPattern: p.W), UInt32(bitPattern: p.maxIter),
            UInt32(bitPattern: p.tOffset),
            p.centerRe.l0, p.centerRe.l7,
            p.centerIm.l0, p.centerIm.l7,
            p.epsRe.l0, p.epsRe.l7,
        ]
        guard let pbuf = renderer.device.makeBuffer(bytes: &p,
                                                    length: MemoryLayout<Params>.stride,
                                                    options: .storageModeShared),
              let obuf = renderer.device.makeBuffer(length: 16 * 4,
                                                    options: .storageModeShared) else {
            throw PTError("buffer allocation failed in selftest")
        }
        try renderer.dispatch(kernel: "paramcheck", buffers: [(obuf, 0), (pbuf, 1)],
                              gridThreads: 1, threadgroup: 1)
        let got = obuf.contents().assumingMemoryBound(to: UInt32.self)
        let fieldNames = ["reStart.hi", "reStart.lo", "imEnd.hi", "imEnd.lo",
                          "convRadius.lo", "n", "H", "W", "maxIter", "tOffset",
                          "centerRe[0]", "centerRe[7]",
                          "centerIm[0]", "centerIm[7]",
                          "epsRe[0]", "epsRe[7]"]
        for i in 0..<16 where got[i] != expected[i] {
            issues.append("Params layout mismatch at \(fieldNames[i]): " +
                          "got 0x\(String(got[i], radix: 16)), expected 0x\(String(expected[i], radix: 16))")
        }
        print("paramcheck: \(issues.isEmpty ? "OK" : "\(issues.count) mismatch(es)")")
    }

    // ---- 2. DF math functions ----
    // Well-conditioned numeric inputs, compared against CPU doubles.
    let numX: [Double] = [
        1e-8, 1e-6, 1e-4, 1e-3, 0.1, 0.25, 0.5, 0.7071067811865476,
        0.999999, 1.0, 1.000001, 1.5, 2.0, 3.0, Double.pi, 10.0,
        100.0, 1e3, 1e6, -0.5, -2.0, -100.0, -1e6,
        123.456, -0.000123, 0.301029995663981, 1e-12, 42.0, -3.141592653589793,
        1e-30, 1e30, 0.6931471805599453, 2.718281828459045, 40.0, -4.0, 1e15,
    ]
    // Second operands: shifted pairs (never exactly aligned with x).
    var ysNum = [Double]()
    for i in 0..<numX.count { ysNum.append(numX[(i + 3) % numX.count]) }

    // Special (x, y) pairs with exact expected semantics (C99 / documented caps).
    let specialX: [Double] = [0.0, -1.0, -1.0, 0.0, 0.0]
    let specialY: [Double] = [0.0, 0.0, -0.0, 1.0, -1.0]

    let xs = numX + specialX
    let ys = ysNum + specialY
    let count = xs.count

    let xsBufData = xs.map { DFPair($0) }
    let ysBufData = ys.map { DFPair($0) }
    guard let xbuf = renderer.device.makeBuffer(bytes: xsBufData,
                                                length: xsBufData.count * MemoryLayout<DFPair>.stride,
                                                options: .storageModeShared),
          let ybuf = renderer.device.makeBuffer(bytes: ysBufData,
                                                length: ysBufData.count * MemoryLayout<DFPair>.stride,
                                                options: .storageModeShared),
          let cbuf = renderer.device.makeBuffer(bytes: [UInt32(count)],
                                                length: 4, options: .storageModeShared),
          let outBuf = renderer.device.makeBuffer(length: 9 * count * 2 * 4,
                                                  options: .storageModeShared) else {
        throw PTError("buffer allocation failed in selftest")
    }
    let fnCount = 9
    try renderer.dispatch(kernel: "selftest",
                          buffers: [(outBuf, 0), (xbuf, 1), (ybuf, 2), (cbuf, 3)],
                          gridThreads: fnCount * count, threadgroup: 64)
    let res = outBuf.contents().assumingMemoryBound(to: Float.self)

    func gpu(_ fn: Int, _ i: Int) -> Double {
        let base = (fn * count + i) * 2
        return Double(res[base]) + Double(res[base + 1])
    }
    func isNan(_ v: Double) -> Bool { v != v }
    func bits(_ v: Double) -> UInt64 { v.bitPattern }

    let fnNames = ["log", "exp", "cos", "sin", "atan2", "sqrt", "div", "mul", "add"]

    // The GPU flushes subnormal results of ordinary arithmetic to zero. DF
    // ops whose intermediates go subnormal (operands outside [1e-20, 1e20])
    // degrade gracefully instead of reaching 48 bits. The renderer never
    // operates in that regime (iteration components stay well inside), so
    // only these synthetic vectors get the coarse tolerance.
    func extreme(_ v: Double) -> Bool { abs(v) > 1e20 || (v != 0 && abs(v) < 1e-20) }

    var maxErr = [Double](repeating: 0, count: fnCount)   // well-conditioned inputs
    var maxErrX = [Double](repeating: 0, count: fnCount)  // extreme synthetic inputs
    var cmpCount = [Int](repeating: 0, count: fnCount)
    var cmpCountX = [Int](repeating: 0, count: fnCount)
    var failCount = [Int](repeating: 0, count: fnCount)

    func record(_ fn: Int, _ i: Int, _ err: Double, _ ok: Bool,
                _ extremeInput: Bool, _ context: String) {
        if ok {
            if extremeInput {
                maxErrX[fn] = max(maxErrX[fn], err)
                cmpCountX[fn] += 1
            } else {
                maxErr[fn] = max(maxErr[fn], err)
                cmpCount[fn] += 1
            }
        } else {
            failCount[fn] += 1
            if issues.count < 40 {
                issues.append("\(fnNames[fn]): \(context) -> error \(err)")
            }
        }
    }

    for i in 0..<count {
        let x = xs[i], y = ys[i]

        // log
        do {
            let got = gpu(0, i)
            if x > 0 {
                let expected = log(x)
                let tol = extreme(x) ? 1e-6 + 1e-7 * abs(expected)
                                     : 1e-10 + 1e-12 * abs(expected)
                record(0, i, abs(got - expected), abs(got - expected) <= tol,
                       extreme(x), "log(\(x)) = \(got), expected \(expected)")
            } else if x < 0 {
                record(0, i, 0, isNan(got), extreme(x),
                       "log(\(x)) = \(got), expected nan")
            } else {
                // x == 0: log(0) must be -inf (bit pattern 0xff800000 in hi)
                let hiBits = Float(got).bitPattern
                record(0, i, 0, hiBits == 0xff800000, extreme(x),
                       "log(0) = \(got), expected -inf")
            }
        }

        // exp (only within the documented cap window [-80, 34])
        do {
            let got = gpu(1, i)
            if x >= -80 && x <= 34 {
                let expected = exp(x)
                let tol = 1e-11 * expected + 1e-300
                record(1, i, abs(got - expected) / expected, abs(got - expected) <= tol,
                       false, "exp(\(x)) = \(got), expected \(expected)")
            } else if x == -100 {
                record(1, i, 0, got == 0.0, false,
                       "exp(-100) = \(got), expected 0 (underflow cap)")
            } else if x == 40 {
                record(1, i, 0, got >= 1e14 && got <= 1.1e15, false,
                       "exp(40) = \(got), expected ~1e15 (overflow cap)")
            }
            // other out-of-window inputs: skipped by design
        }

        // cos / sin (exact reduction only while |x| <= 1e13)
        let cosRef: (Double) -> Double = { Foundation.cos($0) }
        let sinRef: (Double) -> Double = { Foundation.sin($0) }
        for (fn, ref) in [(2, cosRef), (3, sinRef)] {
            let got = gpu(fn, i)
            if abs(x) <= 1e13 {
                let expected = ref(x)
                let tol = 1e-11 + 2e-14 * abs(x)
                record(fn, i, abs(got - expected), abs(got - expected) <= tol,
                       false, "\(fnNames[fn])(\(x)) = \(got), expected \(expected)")
            } else {
                record(fn, i, 0, !isNan(got) && abs(got) <= Double.greatestFiniteMagnitude,
                       false, "\(fnNames[fn])(\(x)) = \(got), expected finite (noisy regime)")
            }
        }

        // atan2 (C99 quadrant semantics)
        do {
            let got = gpu(4, i)
            let expected = atan2(y, x)
            let tol = (extreme(x) || extreme(y)) ? 1e-7 : 1e-10
            record(4, i, abs(got - expected), abs(got - expected) <= tol,
                   extreme(x) || extreme(y),
                   "atan2(\(y), \(x)) = \(got), expected \(expected)")
        }

        // sqrt
        do {
            let got = gpu(5, i)
            if x >= 0 {
                let expected = sqrt(x)
                let tol = (extreme(x) ? 1e-7 : 1e-12) * expected
                record(5, i, abs(got - expected) / max(expected, 1e-300),
                       abs(got - expected) <= tol, extreme(x),
                       "sqrt(\(x)) = \(got), expected \(expected)")
            } else {
                record(5, i, 0, got == 0.0, extreme(x),
                       "sqrt(\(x)) = \(got), expected 0 (documented)")
            }
        }

        // div / mul / add (skip float-range edge cases)
        do {
            let got = gpu(6, i)
            let expected = x / y
            let okRange = y != 0 && !isNan(expected) && abs(expected) <= 1e30 &&
                          (expected == 0 || abs(expected) >= 1e-38)
            if okRange {
                let tol = ((extreme(x) || extreme(y)) ? 1e-7 : 1e-12) * abs(expected) + 1e-300
                record(6, i, abs(got - expected) / abs(expected), abs(got - expected) <= tol,
                       extreme(x) || extreme(y),
                       "\(x)/\(y) = \(got), expected \(expected)")
            }
        }
        do {
            let got = gpu(7, i)
            let expected = x * y
            let okRange = !isNan(expected) && abs(expected) <= 1e30 &&
                          (expected == 0 || abs(expected) >= 1e-38)
            if okRange {
                let tol = ((extreme(x) || extreme(y)) ? 1e-7 : 1e-12) * abs(expected) + 1e-300
                record(7, i, abs(got - expected) / abs(expected), abs(got - expected) <= tol,
                       extreme(x) || extreme(y),
                       "\(x)*\(y) = \(got), expected \(expected)")
            }
        }
        do {
            let got = gpu(8, i)
            let expected = x + y
            let tol = 1e-12 * max(abs(x), abs(y)) + 1e-300
            record(8, i, abs(got - expected) / max(abs(expected), max(abs(x), abs(y))),
                   abs(got - expected) <= tol, false,
                   "\(x)+\(y) = \(got), expected \(expected)")
        }
    }

    // Two error columns: well-conditioned inputs (the regime the renderer
    // lives in) and the synthetic extreme vectors, whose coarse tolerance
    // otherwise dominates a single "max err" column and makes the real
    // accuracy look orders of magnitude worse than it is.
    print(String(format: "%-8@ %16@ %16@ %8@  %@",
                 "func" as NSString, "max err (normal)" as NSString,
                 "max err (extreme)" as NSString, "checked" as NSString,
                 "status" as NSString))
    var allOK = issues.isEmpty
    for fn in 0..<fnCount {
        let status: String
        if failCount[fn] > 0 {
            status = "FAIL (\(failCount[fn]))"
            allOK = false
        } else if cmpCount[fn] + cmpCountX[fn] == 0 {
            status = "skipped"
        } else {
            status = "OK"
        }
        let errX = cmpCountX[fn] > 0
            ? String(format: "%16.3e", maxErrX[fn])
            : String(format: "%16@", "-" as NSString)
        print(String(format: "%-8@ %16.3e %@ %8d  %@",
                     fnNames[fn] as NSString, maxErr[fn], errX as NSString,
                     cmpCount[fn] + cmpCountX[fn], status as NSString))
    }

    // ---- 3. Chunk-index regression ----
    // The host renders in chunks: one output buffer of `count` entries per
    // chunk, read back at [0, count). Kernels must index color[] by tid
    // (chunk-local). A kernel writing color[T] (absolute) would scribble past
    // the end of the buffer and leave entries unwritten. Dispatch with
    // tOffset = 3 against a sentinel-filled buffer to catch that.
    for kernel in ["fillColorPaletteDF", "fillColorPaletteF"] {
        var cp = Params()
        cp.reStart = DFPair(hi: -2.0, lo: 0.0)
        cp.reEnd = DFPair(hi: 2.0, lo: 0.0)
        cp.imStart = DFPair(hi: -2.0, lo: 0.0)
        cp.imEnd = DFPair(hi: 2.0, lo: 0.0)
        cp.convRadius = DFPair(hi: 0.001, lo: 0.0)
        cp.n = 12; cp.H = 5; cp.W = 7; cp.maxIter = 60; cp.tOffset = 3
        let sentinels = [Int32](repeating: 0x7FFF, count: 12)
        guard let pbuf = renderer.device.makeBuffer(bytes: &cp,
                                                    length: MemoryLayout<Params>.stride,
                                                    options: .storageModeShared),
              let obuf = renderer.device.makeBuffer(bytes: sentinels,
                                                    length: 12 * 4,
                                                    options: .storageModeShared) else {
            throw PTError("buffer allocation failed in selftest (chunk-index check)")
        }
        // Threads 0..8 map to T = 3..11 (< n) and must write color[0..9).
        // Threads 9..63 map to T >= n and must not write.
        try renderer.dispatch(kernel: kernel, buffers: [(obuf, 0), (pbuf, 1)],
                              gridThreads: 12, threadgroup: 64)
        let out = obuf.contents().assumingMemoryBound(to: Int32.self)
        let before = issues.count
        for i in 0..<9 where out[i] == 0x7FFF {
            issues.append("\(kernel): color[\(i)] unwritten with tOffset=3 " +
                          "(kernel indexing by absolute T instead of tid)")
        }
        for i in 0..<9 where out[i] < 0 || out[i] > 255 {
            issues.append("\(kernel): color[\(i)] = \(out[i]) outside [0, 255]")
        }
        for i in 9..<12 where out[i] != 0x7FFF {
            issues.append("\(kernel): color[\(i)] written despite T >= n")
        }
        print("chunk-index(\(kernel)): \(issues.count == before ? "OK" : "FAIL")")
    }

    // ---- 4. fpx primitives vs mpmath ground truth ----
    // fpx_vectors.swift (generated by metal/gen_fpx.py) carries the 256-bit
    // fixed-point operands, the op each vector exercises, and the mpmath
    // ground truth evaluated at the exact fpx-rounded operands. The GPU
    // evaluates each vector at its op (one thread per vector); the host
    // compares |got - expected| in ulps against the per-op budget (tol).
    do {
        let vecs = fpxTestVectors
        let cnt = vecs.count
        var xdata = [UInt32](), ydata = [UInt32](), opdata = [Int32]()
        xdata.reserveCapacity(cnt * 8)
        ydata.reserveCapacity(cnt * 8)
        for v in vecs { xdata += v.a; ydata += v.b; opdata.append(v.op) }
        guard let xbuf = renderer.device.makeBuffer(bytes: xdata,
                                                    length: xdata.count * 4,
                                                    options: .storageModeShared),
              let ybuf = renderer.device.makeBuffer(bytes: ydata,
                                                    length: ydata.count * 4,
                                                    options: .storageModeShared),
              let opbuf = renderer.device.makeBuffer(bytes: opdata,
                                                     length: opdata.count * 4,
                                                     options: .storageModeShared),
              let obuf = renderer.device.makeBuffer(length: cnt * 8 * 4,
                                                    options: .storageModeShared) else {
            throw PTError("buffer allocation failed in selftest (fpx)")
        }
        try renderer.dispatch(kernel: "selftestFpx",
                              buffers: [(obuf, 0), (xbuf, 1), (ybuf, 2), (opbuf, 3)],
                              gridThreads: cnt, threadgroup: 64)
        let res = obuf.contents().assumingMemoryBound(to: UInt32.self)
        let fpxFnNames = ["add", "sub", "mul", "div", "exp", "log", "atan2", "cis_c", "cis_s"]
        var worst = [UInt64](repeating: 0, count: fpxFnNames.count)
        let before = issues.count
        for (vi, v) in vecs.enumerated() {
            var got = [UInt32](repeating: 0, count: 8)
            for k in 0..<8 { got[k] = res[vi * 8 + k] }
            let ulps = fpxULPs(got, v.expected)
            let fn = Int(v.op)
            worst[fn] = max(worst[fn], ulps)
            if ulps > v.tol {
                issues.append("fpx \(fpxFnNames[fn]) vec \(vi): off by \(ulps) ulps (tol \(v.tol))")
            }
        }
        let summary = fpxFnNames.enumerated()
            .map { "\($0.element) \(worst[$0.offset])" }.joined(separator: ", ")
        print("fpx selftest: \(issues.count == before ? "OK" : "FAIL") (max ulps: \(summary))")
    }

    // ---- 5. exact decimal -> fpx parser (host-side, no GPU) ----
    do {
        let before = issues.count
        func parseExpect(_ text: String, _ want: [UInt32], _ label: String) {
            do {
                let got = try fpxFromDecimal(text)
                if got.limbs != want {
                    issues.append("fpx parse \(label): \"\(text)\" -> \(got.limbs.map { String($0, radix: 16) }), want \(want.map { String($0, radix: 16) })")
                }
            } catch {
                issues.append("fpx parse \(label): \"\(text)\" threw \(error)")
            }
        }
        // Exact limb patterns (powers of two and small integers).
        parseExpect("0.5", [0, 0, 0, 0x8000_0000, 0, 0, 0, 0], "half")
        parseExpect("1", [0, 0, 0, 0, 1, 0, 0, 0], "one")
        // -1 as fpx is the integer -2^128: upper 128 bits set, lower clear.
        parseExpect("-1", [0, 0, 0, 0,
                           0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF], "neg one")
        // -0.5 = -2^127: bits 127..255 set in two's complement.
        parseExpect("-0.5", [0, 0, 0, 0x8000_0000, 0xFFFF_FFFF, 0xFFFF_FFFF,
                             0xFFFF_FFFF, 0xFFFF_FFFF], "neg half")
        parseExpect("0.25", [0, 0, 0, 0x4000_0000, 0, 0, 0, 0], "quarter")
        parseExpect("9.5367431640625e-07", [0, 0, 0, 0x1000, 0, 0, 0, 0], "2^-20")
        parseExpect("1e-40", [0, 0, 0, 0, 0, 0, 0, 0], "below ulp rounds to 0")
        parseExpect("+3", [0, 0, 0, 0, 3, 0, 0, 0], "plus sign")
        // Proximity: the fpx parse is far finer than a Double, so |fpx -
        // Double(text)| must stay within Double precision.
        for (text, label) in [("0.1", "tenth"), ("0.3", "third"),
                              ("-3.14159265358979323846", "pi 20d"),
                              ("1.25107482035e-06", "default eps"),
                              ("12345.6789", "num"), ("1e30", "big"),
                              ("-0.0805335270615", "default center re"),
                              ("0.000000426876074501", "default center im"),
                              // Regression: plain decimals past ~51 fractional
                              // digits (GUI DecVal::toString output) overran
                              // the limb-packing loop via high zero words in
                              // divRound's quotient; they must parse now.
                              ("0.00000000000013066455588360342916867959630026931230689131906087373921837291947859344327602907", "long plain eps"),
                              ("-0.080533887262405541018157838148884170156306847689320380718483516684063000279962709", "long plain center re")] {
            guard let d = Double(text) else { continue }
            do {
                let v = fpxToDouble(try fpxFromDecimal(text))
                let scale = max(abs(d), 1e-300)
                if abs(v - d) > scale * 1e-14 {
                    issues.append("fpx parse \(label): \"\(text)\" -> \(v), Double says \(d)")
                }
            } catch {
                issues.append("fpx parse \(label): threw \(error)")
            }
        }
        // Malformed / out-of-range input must throw.
        for bad in ["1e39", "1e40", "-1e39", "abc", "1.2.3", "1e", "", "1e99999", "1e+"] {
            do {
                _ = try fpxFromDecimal(bad)
                issues.append("fpx parse: \"\(bad)\" accepted but should throw")
            } catch { /* expected */ }
        }
        print("fpx parse: \(issues.count == before ? "OK" : "FAIL")")
    }

    // ---- 6. refOrbitDeep vs refOrbit (shallow-view cross-check) ----
    // The deep reference iterates the exact decimal center in fpx; the DF
    // reference iterates pixel_re(W/2, H/2). On a shallow view both track
    // the same trajectory, so orb/prref must agree to within df rounding
    // plus the ~1e-16 center-coordinate difference (bounded orbits do not
    // amplify it measurably over this many passes).
    do {
        try runRefOrbitDeepCrossCheck(renderer: renderer, issues: &issues)
    } catch {
        issues.append("refOrbitDeep cross-check threw: \(error)")
    }

    if !issues.isEmpty { allOK = false }
    if allOK {
        print("SELFTEST PASSED")
        return 0
    } else {
        print("SELFTEST FAILED (\(issues.count) issue(s)):")
        for msg in issues { print("  - \(msg)") }
        return 1
    }
}

// ----------------------------------------------------------------------------
// CLI
// ----------------------------------------------------------------------------

struct Options {
    var sharpness: Int?
    var maxIter: Int?
    var centerRe: Double?
    var centerIm: Double?
    var epsilon: Double?        // single: domain half-size
    var epsilon1: Double?       // linzoom: start epsilon
    var epsilonN: Double?       // linzoom: end epsilon
    var domain: [Double]?       // color: reStart reEnd imStart imEnd
    var precision: Int?         // color: convergence radius = 10^-precision
    var frames: Int?            // linzoom: total frame count
    var frame: Int?             // single: frame number (filename); linzoom: render only this frame
    var out: String?
    var raw: String?             // write raw PTFR frames instead of PNG (GUI use)
    var precisionMode: PrecisionMode = .auto
    var shaders: String?
    var perturb = false           // perturbation mode (DF palette path only)
    var deep = false              // deep-zoom mode: fpx reference orbit +
                                  // offset-based perturbation (single only)
    // Raw decimal strings for --center/--epsilon, kept alongside the Doubles:
    // deep mode parses these with fpxFromDecimal so coordinates reach the GPU
    // bit-exact (the Double parse rounds to ~16 digits).
    var centerReStr: String?
    var centerImStr: String?
    var epsilonStr: String?
}

func printUsage() {
    let usage = """
    powertower-metal — Metal port of the CUDA power-tower fractal renderer

    Usage: powertower-metal <command> [options]

    Commands:
      single     Render one frame (main.cu defaults)      -> output/ZoomSpiral5.png
      linzoom    Render zoom-video frames (linzoom.cu)    -> video6/ZoomSpiral%05d.png
      color      Convergence coloring (color.cu defaults) -> ZoomIslesharp.png
      selftest   Verify GPU double-float math vs CPU doubles, fpx fixed-point
                 math vs mpmath ground truth, and struct layout

    Options:
      --sharpness N        Image width in pixels
      --max-iter N         Maximum iterations
      --center RE IM       Domain center (single, linzoom)
      --epsilon E          Domain half-size (single)
      --epsilon1 E         Start epsilon (linzoom, default 3)
      --epsilonN E         End epsilon (linzoom, default 1e-9)
      --domain R0 R1 I0 I1 Explicit domain (color)
      --precision N        Convergence radius exponent, radius = 10^-N (color, default 3)
      --frames N           Total frame count (linzoom, default 1000)
      --frame N            single: frame number for the filename (default 5)
                           linzoom: render only frame N
      --out TEMPLATE       Output path; %d-style specs are filled with the frame number
      --raw PATH           Write a raw PTFR frame (RGBA8 + header) instead of PNG;
                           consumed by the powtowfrac-gui explorer
      --df                 Force double-float kernels (faithful, slower)
      --fast               Force plain float32 kernels (fast, ~24-bit coordinates)
      --perturb            Perturbation mode: float32 delta iteration against a
                           double-float reference orbit (palette mode, DF path,
                           narrow domains only; falls back to DF otherwise)
      --deep               Deep-zoom mode (single only): the reference orbit is
                           iterated in 256-bit fixed point from the exact
                           decimal --center/--epsilon strings, and pixels are
                           perturbed by offsets built from the exact epsilon.
                           Renders the square center±epsilon domain. Implies
                           perturbation; falls back to DF if the reference
                           escapes or |center| < 64 * epsilon.
      --shaders PATH       Path to Shaders.metal (default: search next to the binary)
      -h, --help           Show this help

    Defaults match the original CUDA programs:
      single : 4000px, maxIter 10000, center -0.0805335270615 + 0.000000426876074501i,
               epsilon 1.25107482035e-06
      linzoom: 1000px, maxIter 150, center -1, 1000 frames, epsilon 3 -> 1e-09
      color  : 2000px, maxIter 20000, precision 3, domain [-0.193,-0.183] x [0.23,0.24]

    Precision: by default the host picks float32 kernels when pixel steps are
    comfortably representable in float32, and double-float (~48-bit) kernels
    otherwise (deep zooms). See metal/README.md for details and known
    divergences from the CUDA originals.

    Examples:
      powertower-metal single
      powertower-metal single --sharpness 2000 --max-iter 20000
      powertower-metal linzoom --frames 200 --frame 150
      powertower-metal color --sharpness 1000
      powertower-metal selftest
    """
    print(usage)
}

func parseOptions() throws -> (String, Options) {
    var args = Array(CommandLine.arguments.dropFirst())
    var command: String?
    var o = Options()

    func needValue(_ flag: String) throws -> String {
        guard let v = args.first else {
            throw PTError("\(flag) requires a value")
        }
        args.removeFirst()
        return v
    }
    func parseInt(_ flag: String) throws -> Int {
        let s = try needValue(flag)
        guard let v = Int(s) else { throw PTError("\(flag) expects an integer, got '\(s)'") }
        return v
    }
    func parseDouble(_ flag: String) throws -> Double {
        let s = try needValue(flag)
        guard let v = Double(s) else { throw PTError("\(flag) expects a number, got '\(s)'") }
        return v
    }

    while let a = args.first {
        args.removeFirst()
        switch a {
        case "-h", "--help":
            printUsage()
            exit(0)
        case "--sharpness": o.sharpness = try parseInt(a)
        case "--max-iter":  o.maxIter = try parseInt(a)
        case "--center":
            let reS = try needValue(a + " <re>")
            let imS = try needValue(a + " <im>")
            guard let reV = Double(reS) else {
                throw PTError("--center <re> expects a number, got '\(reS)'")
            }
            guard let imV = Double(imS) else {
                throw PTError("--center <im> expects a number, got '\(imS)'")
            }
            o.centerRe = reV; o.centerIm = imV
            o.centerReStr = reS; o.centerImStr = imS
        case "--epsilon":
            let s = try needValue(a)
            guard let v = Double(s) else {
                throw PTError("--epsilon expects a number, got '\(s)'")
            }
            o.epsilon = v
            o.epsilonStr = s
        case "--epsilon1":  o.epsilon1 = try parseDouble(a)
        case "--epsilonN":  o.epsilonN = try parseDouble(a)
        case "--domain":
            var vals = [Double]()
            for _ in 0..<4 { vals.append(try parseDouble(a)) }
            o.domain = vals
        case "--precision": o.precision = try parseInt(a)
        case "--frames":    o.frames = try parseInt(a)
        case "--frame":     o.frame = try parseInt(a)
        case "--out":       o.out = try needValue(a)
        case "--raw":       o.raw = try needValue(a)
        case "--df":
            guard o.precisionMode != .fast else { throw PTError("--df and --fast are mutually exclusive") }
            o.precisionMode = .df
        case "--fast":
            guard o.precisionMode != .df else { throw PTError("--df and --fast are mutually exclusive") }
            o.precisionMode = .fast
        case "--shaders":   o.shaders = try needValue(a)
        case "--perturb":   o.perturb = true
        case "--deep":
            guard o.precisionMode != .fast else {
                throw PTError("--deep and --fast are mutually exclusive")
            }
            o.deep = true
        default:
            if a.hasPrefix("-") { throw PTError("unknown option '\(a)' (try --help)") }
            guard command == nil else { throw PTError("unexpected argument '\(a)'") }
            command = a
        }
    }

    guard let cmd = command else {
        printUsage()
        throw PTError("no command given")
    }
    if o.deep, cmd != "single" {
        throw PTError("--deep is only supported for the 'single' command")
    }
    switch cmd {
    case "single", "linzoom", "color", "selftest":
        return (cmd, o)
    default:
        throw PTError("unknown command '\(cmd)' (try --help)")
    }
}

// ----------------------------------------------------------------------------
// Entry point
// ----------------------------------------------------------------------------

do {
    let (command, options) = try parseOptions()
    let code: Int32
    switch command {
    case "single":   code = try cmdSingle(o: options)
    case "linzoom":  code = try cmdLinzoom(o: options)
    case "color":    code = try cmdColor(o: options)
    case "selftest": code = try runSelftest(o: options)
    default:         code = 1
    }
    exit(code)
} catch {
    FileHandle.standardError.write(Data("error: \(error)\n".utf8))
    exit(1)
}