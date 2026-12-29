// Fixed Metal HOST for evolving tract's `reduce_nd3` kernel. Compiled once with swiftc.
//
// Mirrors tract's real dispatch (metal/src/kernels/nn/reduce.rs):
//   input reshaped to rank 3 [outer, K, inner], natural strides
//   buffers: 0 = input, 1 = output, 2 = input_shape[3], 3 = input_strides[3], 4 = output_strides[3]
//   grid   : { width: inner, height: 1, depth: outer }   (one threadgroup per output element)
//   group  : { width: min(32, K), 1, 1 }                 (one simdgroup)
//
// A kernel file may request a wider threadgroup with a `// TGSIZE: <n>` line; that mirrors a
// change tract's Rust dispatch could also make. Everything else is fixed.
//
// Candidate and baseline are compiled in ONE process and timed round-robin so that GPU clock
// drift and machine load hit both equally; the reported ratio is what the evaluator scores.
//
// Usage: host <cand.metal> <base.metal> <entry> <outer> <K> <inner> [reps] [trials]
// Prints ONE json line.

import Metal
import Foundation

func die(_ m: String) -> Never {
    let clean = m.replacingOccurrences(of: "\"", with: "'").replacingOccurrences(of: "\n", with: " ")
    print("{\"ok\": false, \"error\": \"\(clean)\"}")
    exit(0)
}

let args = CommandLine.arguments
guard args.count >= 7 else { die("usage: host cand.metal base.metal entry outer K inner [reps] [trials]") }
let candPath = args[1]
let basePath = args[2]
let entry = args[3]
let OUTER = Int(args[4])!
let K = Int(args[5])!
let INNER = Int(args[6])!
let REPS = args.count > 7 ? Int(args[7])! : 30
let TRIALS = args.count > 8 ? Int(args[8])! : 3
// 0 = uniform random, 1 = all equal, 2 = large positive, 3 = large negative, 4 = single spike
let MODE = args.count > 9 ? Int(args[9])! : 0

let N = OUTER * K * INNER
let NOUT = OUTER * INNER

guard let dev = MTLCreateSystemDefaultDevice() else { die("no metal device") }
let q = dev.makeCommandQueue()!

struct Variant {
    let pipe: MTLComputePipelineState
    let tg: MTLSize
    let out: MTLBuffer
}

func load(_ path: String, _ label: String) -> Variant {
    guard let src = try? String(contentsOfFile: path, encoding: .utf8) else { die("cannot read \(path)") }
    // Threadgroup width policy. Absent -> tract's current rule, min(32, K): one simdgroup per
    // output element. `// TGPOLICY: div=D cap=C mink=M` is the MLX-style adaptive rule: rows
    // longer than M get ceil(K/D) threads (rounded to a simdgroup, capped at C), so a dispatch
    // with few output elements still fills the GPU. Expressible in tract's Rust dispatch as-is.
    var tgRequest = min(32, K)
    if let r = src.range(of: "// TGSIZE:") {
        let rest = src[r.upperBound...].prefix(while: { $0 != "\n" }).trimmingCharacters(in: .whitespaces)
        if let v = Int(rest.prefix(while: { $0.isNumber })), v > 0 { tgRequest = v }
    }
    if let r = src.range(of: "// TGPOLICY:") {
        let line = String(src[r.upperBound...].prefix(while: { $0 != "\n" }))
        func field(_ name: String, _ dflt: Int) -> Int {
            guard let fr = line.range(of: name + "=") else { return dflt }
            let digits = line[fr.upperBound...].prefix(while: { $0.isNumber })
            return Int(digits) ?? dflt
        }
        let div = max(1, field("div", 4)), cap = max(32, field("cap", 1024))
        let mink = field("mink", 512)
        // contig=1: only widen when the reduce axis is contiguous (inner == 1). A wide
        // threadgroup on a strided reduce spreads its lanes `inner` elements apart and destroys
        // locality; tract's Rust dispatch knows the strides, so it can make the same call.
        let contigOnly = field("contig", 0) != 0
        if K <= mink || (contigOnly && INNER != 1) {
            tgRequest = min(32, K)
        } else {
            let want = ((K + div - 1) / div + 31) / 32 * 32
            tgRequest = min(max(want, 32), cap)
        }
    }
    let lib: MTLLibrary
    do { lib = try dev.makeLibrary(source: src, options: nil) }
    catch { die("\(label)_compile_error: \(error.localizedDescription)") }
    guard let fn = lib.makeFunction(name: entry) else { die("\(label): no function named \(entry)") }
    let pipe: MTLComputePipelineState
    do { pipe = try dev.makeComputePipelineState(function: fn) }
    catch { die("\(label)_pipeline_error: \(error.localizedDescription)") }

    var w = min(tgRequest, pipe.maxTotalThreadsPerThreadgroup)
    w = min(w, max(32, ((K + 31) / 32) * 32))
    if K < 32 { w = min(w, K) }
    let outBuf = dev.makeBuffer(length: max(NOUT, 1) * 4, options: .storageModeShared)!
    memset(outBuf.contents(), 0xCD, max(NOUT, 1) * 4)
    return Variant(pipe: pipe, tg: MTLSize(width: w, height: 1, depth: 1), out: outBuf)
}

let cand = load(candPath, "cand")
let base = load(basePath, "base")

// ---- input: deterministic xorshift, uniform in [-1, 1] ----
var input = [Float](repeating: 0, count: N)
var s: UInt64 = 0x9E3779B97F4A7C15
for i in 0..<N {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17
    let u = Float(s >> 40) / Float(1 << 23) - 1.0     // uniform in [-1, 1]
    switch MODE {
    case 1: input[i] = 0.375
    case 2: input[i] = 1e6 + u * 1e3
    case 3: input[i] = -1e6 + u * 1e3
    case 4: input[i] = (i % (K * INNER) == (7 * INNER)) ? 1e5 : u * 1e-3
    default: input[i] = u
    }
}

let inBuf = input.withUnsafeBufferPointer {
    dev.makeBuffer(bytes: $0.baseAddress!, length: N * 4, options: .storageModeShared)!
}

var shape: [UInt64] = [UInt64(OUTER), UInt64(K), UInt64(INNER)]
var istr: [UInt64] = [UInt64(K * INNER), UInt64(INNER), 1]
var ostr: [UInt64] = [UInt64(INNER), UInt64(INNER), 1]
let shapeBuf = dev.makeBuffer(bytes: &shape, length: 24, options: .storageModeShared)!
let istrBuf = dev.makeBuffer(bytes: &istr, length: 24, options: .storageModeShared)!
let ostrBuf = dev.makeBuffer(bytes: &ostr, length: 24, options: .storageModeShared)!
let grid = MTLSize(width: INNER, height: 1, depth: OUTER)

func dispatchOnce(_ cb: MTLCommandBuffer, _ v: Variant) {
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(v.pipe)
    enc.setBuffer(inBuf, offset: 0, index: 0)
    enc.setBuffer(v.out, offset: 0, index: 1)
    enc.setBuffer(shapeBuf, offset: 0, index: 2)
    enc.setBuffer(istrBuf, offset: 0, index: 3)
    enc.setBuffer(ostrBuf, offset: 0, index: 4)
    enc.dispatchThreadgroups(grid, threadsPerThreadgroup: v.tg)
    enc.endEncoding()
}

func runOnce(_ v: Variant) {
    let cb = q.makeCommandBuffer()!; dispatchOnce(cb, v); cb.commit(); cb.waitUntilCompleted()
    if cb.status != .completed { die("dispatch_failed") }
}

func timeIt(_ v: Variant) -> Double {
    let cb = q.makeCommandBuffer()!
    for _ in 0..<REPS { dispatchOnce(cb, v) }
    cb.commit(); cb.waitUntilCompleted()
    if cb.status != .completed { die("dispatch_failed_timing") }
    return cb.gpuEndTime - cb.gpuStartTime
}

runOnce(cand); runOnce(cand)
runOnce(base); runOnce(base)

// ---- correctness over the FULL output, candidate vs f64 CPU reference ----
let isMax = entry.contains("max")
let outC = cand.out.contents().bindMemory(to: Float.self, capacity: max(NOUT, 1))
let outB = base.out.contents().bindMemory(to: Float.self, capacity: max(NOUT, 1))
var maxAbsErr = 0.0
var baseMaxAbsErr = 0.0     // tract's own kernel vs the same f64 reference
var slackViolation = 0.0
var exactMismatches = 0
var baseDiff = 0            // candidate vs baseline kernel, bit level (informational)
input.withUnsafeBufferPointer { ip in
    let p = ip.baseAddress!
    for o in 0..<OUTER {
        for j in 0..<INNER {
            let bidx = o * K * INNER + j
            var ref = 0.0
            if isMax {
                var m = -Float.infinity
                for i in 0..<K { m = max(m, p[bidx + i * INNER]) }
                ref = Double(m)
            } else {
                var acc = 0.0
                for i in 0..<K { acc += Double(p[bidx + i * INNER]) }
                ref = acc
            }
            let got = Double(outC[o * INNER + j])
            let err = abs(got - ref)
            if err > maxAbsErr { maxAbsErr = err }
            // tract Approximation::Approximate for f32: atol 1e-4, rtol 5e-4
            let slack = 1e-4 + 5e-4 * abs(ref)
            if err > slack { slackViolation = max(slackViolation, err - slack) }
            if isMax && got != ref { exactMismatches += 1 }
            if outC[o * INNER + j] != outB[o * INNER + j] { baseDiff += 1 }
            baseMaxAbsErr = max(baseMaxAbsErr, abs(Double(outB[o * INNER + j]) - ref))
        }
    }
}

// ---- timing: round-robin candidate / baseline, best of TRIALS each ----
var bestC = Double.greatestFiniteMagnitude
var bestB = Double.greatestFiniteMagnitude
_ = timeIt(cand); _ = timeIt(base)     // clocks ramp up on the first ones
for trial in 0..<TRIALS {
    if trial % 2 == 0 { bestC = min(bestC, timeIt(cand)) }
    bestB = min(bestB, timeIt(base))
    if trial % 2 == 1 { bestC = min(bestC, timeIt(cand)) }
}

let gelemC = Double(N) * Double(REPS) / bestC / 1e9
let gelemB = Double(N) * Double(REPS) / bestB / 1e9
let gbpsC = (Double(N) * 4.0 + Double(NOUT) * 4.0) * Double(REPS) / bestC / 1e9
let gbpsB = (Double(N) * 4.0 + Double(NOUT) * 4.0) * Double(REPS) / bestB / 1e9
// A candidate is correct if it meets tract's Approximate contract, or - where f32 accumulation
// already breaks that contract for tract's own kernel - if it is no worse than tract's kernel.
let ok = (isMax ? exactMismatches == 0
                : (slackViolation == 0.0 || maxAbsErr <= 2.0 * baseMaxAbsErr))
print(String(format: "{\"ok\": %@, \"speedup\": %.4f, \"cand_gelem_s\": %.4f, \"base_gelem_s\": %.4f, \"cand_gbps\": %.2f, \"base_gbps\": %.2f, \"max_abs_err\": %.3e, \"base_max_abs_err\": %.3e, \"slack_violation\": %.3e, \"exact_mismatches\": %d, \"differs_from_baseline\": %d,\"cand_tg\": %d, \"outer\": %d, \"k\": %d, \"inner\": %d, \"mode\": %d, \"entry\": \"%@\"}",
             ok ? "true" : "false", gelemC / gelemB, gelemC, gelemB, gbpsC, gbpsB,
             maxAbsErr, baseMaxAbsErr, slackViolation, exactMismatches, baseDiff, cand.tg.width, OUTER, K, INNER, MODE, entry))
