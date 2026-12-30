import Foundation
import Metal
import simd

// ============================================================================
// metal-fft-2d-convolve
// Live macOS Metal GPU Radix-2 2D FFT + Frequency-Domain Convolution vs.
// Direct Spatial 2D Circular Convolution across 256x256, 512x512, 1024x1024
// and non-separable 7x7, 15x15, 31x31 kernels on Intel(R) Iris(TM) Graphics 6000.
// Audits exact crossover point, Parseval energy error, FFT->IFFT round-trip
// error, and FFT-vs-Spatial numerical parity.
// ============================================================================

struct FFTParams {
    var n: UInt32
    var logN: UInt32
    var sign: Float
    var scale: Float
}

struct TransposeParams {
    var n: UInt32
    var pad0: UInt32 = 0
    var pad1: UInt32 = 0
    var pad2: UInt32 = 0
}

struct SpatialParams {
    var n: UInt32
    var mask: UInt32
    var radius: Int32
    var kernelDim: UInt32
}

struct ComplexF {
    var re: Float
    var im: Float
}

func round2(_ x: Double) -> Double { (x * 100.0).rounded() / 100.0 }
func round3(_ x: Double) -> Double { (x * 1000.0).rounded() / 1000.0 }
func round4(_ x: Double) -> Double { (x * 10000.0).rounded() / 10000.0 }

// Deterministic multi-frequency synthetic test image (zone plate + geometric edges + impulses)
func makeTestImage(n: Int) -> [Float] {
    var img = [Float](repeating: 0.0, count: n * n)
    let invN = 1.0 / Double(n)
    for y in 0..<n {
        let ny = Double(y) * invN - 0.5
        for x in 0..<n {
            let nx = Double(x) * invN - 0.5
            let r2 = nx * nx + ny * ny
            let chirp = 0.35 * sin(24.0 * Double.pi * r2) + 0.25 * cos(14.0 * Double.pi * (nx * 0.7 + ny * 0.4))
            let box: Double = (abs(nx - 0.12) < 0.16 && abs(ny + 0.08) < 0.11) ? 0.65 : 0.0
            let ring: Double = abs(sqrt(r2) - 0.31) < 0.015 ? 0.55 : 0.0
            img[y * n + x] = Float(0.5 + chirp + box + ring)
        }
    }
    return img
}

// Non-separable oriented anisotropic Gabor-Gaussian PSF kernel (cannot be factored into 1D passes)
func makeAnisotropicKernel(kDim: Int) -> [Float] {
    let r = kDim / 2
    let sigmaX = Double(r) * 0.48
    let sigmaY = Double(r) * 0.24
    let theta = 0.58 // ~33 deg rotated anisotropic kernel (non-separable)
    let ct = cos(theta), st = sin(theta)
    var ker = [Float](repeating: 0.0, count: kDim * kDim)
    var sumAbs = 0.0
    for ky in -r...r {
        for kx in -r...r {
            let xr = Double(kx) * ct + Double(ky) * st
            let yr = -Double(kx) * st + Double(ky) * ct
            let env = exp(-0.5 * ((xr * xr) / (sigmaX * sigmaX) + (yr * yr) / (sigmaY * sigmaY)))
            let mod = 0.65 + 0.35 * cos(0.75 * xr)
            let w = env * mod
            ker[(ky + r) * kDim + (kx + r)] = Float(w)
            sumAbs += abs(w)
        }
    }
    let norm = Float(1.0 / max(sumAbs, 1e-12))
    for i in 0..<ker.count { ker[i] *= norm }
    return ker
}

func padKernelForCircularFFT(ker: [Float], kDim: Int, n: Int) -> [ComplexF] {
    let r = kDim / 2
    let mask = n - 1
    var padded = [ComplexF](repeating: ComplexF(re: 0, im: 0), count: n * n)
    for ky in -r...r {
        let py = (ky + n) & mask
        for kx in -r...r {
            let px = (kx + n) & mask
            padded[py * n + px] = ComplexF(re: ker[(ky + r) * kDim + (kx + r)], im: 0.0)
        }
    }
    return padded
}

final class MetalFFTConvolveEngine {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let fftRowsPipe: MTLComputePipelineState
    let transposePipe: MTLComputePipelineState
    let mulPipe: MTLComputePipelineState
    let spatialPipe: MTLComputePipelineState

    init(device: MTLDevice, queue: MTLCommandQueue, shaderPath: String) throws {
        self.device = device
        self.queue = queue
        let src = try String(contentsOfFile: shaderPath, encoding: .utf8)
        let lib = try device.makeLibrary(source: src, options: nil)
        func pipe(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw NSError(domain: "MetalFFT", code: 1, userInfo: [NSLocalizedDescriptionKey: "Missing kernel \(name)"])
            }
            return try device.makeComputePipelineState(function: fn)
        }
        self.fftRowsPipe = try pipe("fft_1d_rows_slm")
        self.transposePipe = try pipe("transpose_complex_16x16")
        self.mulPipe = try pipe("complex_pointwise_mul")
        self.spatialPipe = try pipe("spatial_convolve_2d")
    }

    func makeTwiddleBuffer(n: Int) -> MTLBuffer {
        let halfN = n / 2
        var tw = [ComplexF](repeating: ComplexF(re: 1, im: 0), count: halfN)
        for k in 0..<halfN {
            let ang = -2.0 * Double.pi * Double(k) / Double(n)
            tw[k] = ComplexF(re: Float(cos(ang)), im: Float(sin(ang)))
        }
        return device.makeBuffer(bytes: tw, length: halfN * MemoryLayout<ComplexF>.stride, options: .storageModeShared)!
    }

    // Forward 2D FFT leaving spectrum in transposed orientation (3 coalesced dispatches)
    func encodeFFT2DForwardTransposed(
        encoder: MTLComputeCommandEncoder,
        inBuf: MTLBuffer,
        tmpBuf: MTLBuffer,
        outSpecBuf: MTLBuffer,
        twBuf: MTLBuffer,
        n: Int,
        logN: Int
    ) {
        var fp = FFTParams(n: UInt32(n), logN: UInt32(logN), sign: -1.0, scale: 1.0)
        var tp = TransposeParams(n: UInt32(n))
        let rowGrid = MTLSize(width: n, height: 1, depth: 1)
        let rowTG = MTLSize(width: n / 2, height: 1, depth: 1)
        let trGrid = MTLSize(width: (n + 15) / 16, height: (n + 15) / 16, depth: 1)
        let trTG = MTLSize(width: 16, height: 16, depth: 1)

        // 1. Row FFT: inBuf -> tmpBuf
        encoder.setComputePipelineState(fftRowsPipe)
        encoder.setBuffer(inBuf, offset: 0, index: 0)
        encoder.setBuffer(tmpBuf, offset: 0, index: 1)
        encoder.setBuffer(twBuf, offset: 0, index: 2)
        encoder.setBytes(&fp, length: MemoryLayout<FFTParams>.stride, index: 3)
        encoder.dispatchThreadgroups(rowGrid, threadsPerThreadgroup: rowTG)

        // 2. Coalesced 16x16 Transpose: tmpBuf -> outSpecBuf
        encoder.setComputePipelineState(transposePipe)
        encoder.setBuffer(tmpBuf, offset: 0, index: 0)
        encoder.setBuffer(outSpecBuf, offset: 0, index: 1)
        encoder.setBytes(&tp, length: MemoryLayout<TransposeParams>.stride, index: 2)
        encoder.dispatchThreadgroups(trGrid, threadsPerThreadgroup: trTG)

        // 3. Column FFT (as rows in transposed layout, in-place): outSpecBuf -> outSpecBuf
        encoder.setComputePipelineState(fftRowsPipe)
        encoder.setBuffer(outSpecBuf, offset: 0, index: 0)
        encoder.setBuffer(outSpecBuf, offset: 0, index: 1)
        encoder.setBuffer(twBuf, offset: 0, index: 2)
        encoder.setBytes(&fp, length: MemoryLayout<FFTParams>.stride, index: 3)
        encoder.dispatchThreadgroups(rowGrid, threadsPerThreadgroup: rowTG)
    }

    // Inverse 2D FFT from transposed spectrum back to original orientation (3 coalesced dispatches)
    func encodeIFFT2DFromTransposed(
        encoder: MTLComputeCommandEncoder,
        specBuf: MTLBuffer,
        tmpBuf: MTLBuffer,
        outBuf: MTLBuffer,
        twBuf: MTLBuffer,
        n: Int,
        logN: Int
    ) {
        var ip = FFTParams(n: UInt32(n), logN: UInt32(logN), sign: 1.0, scale: 1.0 / Float(n))
        var tp = TransposeParams(n: UInt32(n))
        let rowGrid = MTLSize(width: n, height: 1, depth: 1)
        let rowTG = MTLSize(width: n / 2, height: 1, depth: 1)
        let trGrid = MTLSize(width: (n + 15) / 16, height: (n + 15) / 16, depth: 1)
        let trTG = MTLSize(width: 16, height: 16, depth: 1)

        // 1. Inverse Column FFT (in-place on transposed spectrum)
        encoder.setComputePipelineState(fftRowsPipe)
        encoder.setBuffer(specBuf, offset: 0, index: 0)
        encoder.setBuffer(specBuf, offset: 0, index: 1)
        encoder.setBuffer(twBuf, offset: 0, index: 2)
        encoder.setBytes(&ip, length: MemoryLayout<FFTParams>.stride, index: 3)
        encoder.dispatchThreadgroups(rowGrid, threadsPerThreadgroup: rowTG)

        // 2. Transpose back to original orientation: specBuf -> tmpBuf
        encoder.setComputePipelineState(transposePipe)
        encoder.setBuffer(specBuf, offset: 0, index: 0)
        encoder.setBuffer(tmpBuf, offset: 0, index: 1)
        encoder.setBytes(&tp, length: MemoryLayout<TransposeParams>.stride, index: 2)
        encoder.dispatchThreadgroups(trGrid, threadsPerThreadgroup: trTG)

        // 3. Inverse Row FFT: tmpBuf -> outBuf
        encoder.setComputePipelineState(fftRowsPipe)
        encoder.setBuffer(tmpBuf, offset: 0, index: 0)
        encoder.setBuffer(outBuf, offset: 0, index: 1)
        encoder.setBuffer(twBuf, offset: 0, index: 2)
        encoder.setBytes(&ip, length: MemoryLayout<FFTParams>.stride, index: 3)
        encoder.dispatchThreadgroups(rowGrid, threadsPerThreadgroup: rowTG)
    }

    func runSizeSuite(n: Int, kernelDims: [Int], exportVerifyDir: String?) throws -> (
        fftAudit: [String: Any],
        convolveRecords: [[String: Any]]
    ) {
        let logN = Int(round(log2(Double(n))))
        let count = n * n
        let complexBytes = count * MemoryLayout<ComplexF>.stride
        let realBytes = count * MemoryLayout<Float>.stride

        let imgReal = makeTestImage(n: n)
        let imgComplex = imgReal.map { ComplexF(re: $0, im: 0.0) }

        let imgRealBuf = device.makeBuffer(bytes: imgReal, length: realBytes, options: .storageModeShared)!
        let imgCompBuf = device.makeBuffer(bytes: imgComplex, length: complexBytes, options: .storageModeShared)!
        let tmpBuf = device.makeBuffer(length: complexBytes, options: .storageModeShared)!
        let specBuf = device.makeBuffer(length: complexBytes, options: .storageModeShared)!
        let outCompBuf = device.makeBuffer(length: complexBytes, options: .storageModeShared)!
        let kerPaddedBuf = device.makeBuffer(length: complexBytes, options: .storageModeShared)!
        let kerSpecBuf = device.makeBuffer(length: complexBytes, options: .storageModeShared)!
        let outSpatialBuf = device.makeBuffer(length: realBytes, options: .storageModeShared)!
        let twBuf = makeTwiddleBuffer(n: n)

        let warmup = 4
        let timed = (n == 1024) ? 15 : 25

        // A. Benchmark Forward 2D FFT alone + Parseval energy audit
        var fwdGpu: [Double] = []
        for r in 0..<(warmup + timed) {
            let cmd = queue.makeCommandBuffer()!
            if let enc = cmd.makeComputeCommandEncoder() {
                encodeFFT2DForwardTransposed(encoder: enc, inBuf: imgCompBuf, tmpBuf: tmpBuf, outSpecBuf: specBuf, twBuf: twBuf, n: n, logN: logN)
                enc.endEncoding()
            }
            cmd.commit()
            cmd.waitUntilCompleted()
            let ms = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0
            if r >= warmup && ms > 0 { fwdGpu.append(ms) }
        }
        fwdGpu.sort()
        let medFwdMs = fwdGpu[fwdGpu.count / 2]

        // Parseval energy conservation: sum(|x|^2) == (1 / N^2) * sum(|X|^2)
        var spatialEnergy = 0.0
        for v in imgReal { spatialEnergy += Double(v) * Double(v) }
        let specPtr = specBuf.contents().bindMemory(to: ComplexF.self, capacity: count)
        var freqEnergyRaw = 0.0
        for i in 0..<count {
            let c = specPtr[i]
            freqEnergyRaw += Double(c.re) * Double(c.re) + Double(c.im) * Double(c.im)
        }
        let freqEnergyScaled = freqEnergyRaw / Double(count)
        let parsevalRelErr = abs(spatialEnergy - freqEnergyScaled) / max(spatialEnergy, 1e-12)

        // B. Benchmark FFT -> IFFT round-trip parity
        var rtGpu: [Double] = []
        for r in 0..<(warmup + timed) {
            let cmd = queue.makeCommandBuffer()!
            if let enc = cmd.makeComputeCommandEncoder() {
                encodeFFT2DForwardTransposed(encoder: enc, inBuf: imgCompBuf, tmpBuf: tmpBuf, outSpecBuf: specBuf, twBuf: twBuf, n: n, logN: logN)
                encodeIFFT2DFromTransposed(encoder: enc, specBuf: specBuf, tmpBuf: tmpBuf, outBuf: outCompBuf, twBuf: twBuf, n: n, logN: logN)
                enc.endEncoding()
            }
            cmd.commit()
            cmd.waitUntilCompleted()
            let ms = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0
            if r >= warmup && ms > 0 { rtGpu.append(ms) }
        }
        rtGpu.sort()
        let medRtMs = rtGpu[rtGpu.count / 2]

        let rtPtr = outCompBuf.contents().bindMemory(to: ComplexF.self, capacity: count)
        var rtMaxReErr = 0.0, rtMaxImErr = 0.0, rtSumSq = 0.0
        for i in 0..<count {
            let dre = abs(Double(rtPtr[i].re) - Double(imgReal[i]))
            let dim = abs(Double(rtPtr[i].im))
            rtMaxReErr = max(rtMaxReErr, dre)
            rtMaxImErr = max(rtMaxImErr, dim)
            rtSumSq += dre * dre + dim * dim
        }
        let rtRmse = sqrt(rtSumSq / Double(count))

        print(String(format: "[FFT2D %4dx%-4d] Fwd=%.3f ms | Fwd+Inv=%.3f ms | ParsevalRelErr=%.3e | RTMaxErr=%.3e (Im=%.3e, RMSE=%.3e)",
                     n, n, medFwdMs, medRtMs, parsevalRelErr, rtMaxReErr, rtMaxImErr, rtRmse))

        if let vdir = exportVerifyDir, n == 256 {
            let origData = imgReal.withUnsafeBufferPointer { Data(buffer: $0) }
            try origData.write(to: URL(fileURLWithPath: "\(vdir)/img_256.bin"))
            let rtOut = Array(UnsafeBufferPointer(start: rtPtr, count: count))
            let rtData = rtOut.withUnsafeBufferPointer { Data(buffer: $0) }
            try rtData.write(to: URL(fileURLWithPath: "\(vdir)/fft_rt_256.bin"))
            // Re-run forward to capture clean spectrum for Python Parseval audit
            let cmd = queue.makeCommandBuffer()!
            if let enc = cmd.makeComputeCommandEncoder() {
                encodeFFT2DForwardTransposed(encoder: enc, inBuf: imgCompBuf, tmpBuf: tmpBuf, outSpecBuf: specBuf, twBuf: twBuf, n: n, logN: logN)
                enc.endEncoding()
            }
            cmd.commit(); cmd.waitUntilCompleted()
            let spOut = Array(UnsafeBufferPointer(start: specPtr, count: count))
            let spData = spOut.withUnsafeBufferPointer { Data(buffer: $0) }
            try spData.write(to: URL(fileURLWithPath: "\(vdir)/fft_spec_256.bin"))
        }

        let fftAudit: [String: Any] = [
            "size": "\(n)x\(n)",
            "dim": n,
            "pixels": count,
            "forward_fft_gpu_ms": round3(medFwdMs),
            "roundtrip_fft_ifft_gpu_ms": round3(medRtMs),
            "spatial_energy": round4(spatialEnergy),
            "freq_energy_scaled": round4(freqEnergyScaled),
            "parseval_rel_error": parsevalRelErr,
            "roundtrip_max_abs_err": rtMaxReErr,
            "roundtrip_max_imag_err": rtMaxImErr,
            "roundtrip_rmse": rtRmse
        ]

        // C. Frequency-Domain Convolution vs Direct Spatial 2D Convolution across 7x7, 15x15, 31x31
        var convolveRecords: [[String: Any]] = []
        var countU32 = UInt32(count)
        let mulGrid = MTLSize(width: (count + 255) / 256, height: 1, depth: 1)
        let mulTG = MTLSize(width: 256, height: 1, depth: 1)
        let spGrid = MTLSize(width: (n + 15) / 16, height: (n + 15) / 16, depth: 1)
        let spTG = MTLSize(width: 16, height: 16, depth: 1)

        for kDim in kernelDims {
            let ker = makeAnisotropicKernel(kDim: kDim)
            let kerPadded = padKernelForCircularFFT(ker: ker, kDim: kDim, n: n)
            let kerRealBuf = device.makeBuffer(bytes: ker, length: ker.count * MemoryLayout<Float>.stride, options: .storageModeShared)!
            memcpy(kerPaddedBuf.contents(), kerPadded, complexBytes)

            // Pre-transform kernel spectrum once for steady-state measurement
            do {
                let cmd = queue.makeCommandBuffer()!
                if let enc = cmd.makeComputeCommandEncoder() {
                    encodeFFT2DForwardTransposed(encoder: enc, inBuf: kerPaddedBuf, tmpBuf: tmpBuf, outSpecBuf: kerSpecBuf, twBuf: twBuf, n: n, logN: logN)
                    enc.endEncoding()
                }
                cmd.commit(); cmd.waitUntilCompleted()
            }

            // 1. Steady-state FFT convolution (pre-transformed kernel spectrum)
            var fftSteadyGpu: [Double] = []
            for r in 0..<(warmup + timed) {
                let cmd = queue.makeCommandBuffer()!
                if let enc = cmd.makeComputeCommandEncoder() {
                    encodeFFT2DForwardTransposed(encoder: enc, inBuf: imgCompBuf, tmpBuf: tmpBuf, outSpecBuf: specBuf, twBuf: twBuf, n: n, logN: logN)
                    enc.setComputePipelineState(mulPipe)
                    enc.setBuffer(specBuf, offset: 0, index: 0)
                    enc.setBuffer(kerSpecBuf, offset: 0, index: 1)
                    enc.setBytes(&countU32, length: MemoryLayout<UInt32>.stride, index: 2)
                    enc.dispatchThreadgroups(mulGrid, threadsPerThreadgroup: mulTG)
                    encodeIFFT2DFromTransposed(encoder: enc, specBuf: specBuf, tmpBuf: tmpBuf, outBuf: outCompBuf, twBuf: twBuf, n: n, logN: logN)
                    enc.endEncoding()
                }
                cmd.commit(); cmd.waitUntilCompleted()
                let ms = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0
                if r >= warmup && ms > 0 { fftSteadyGpu.append(ms) }
            }
            fftSteadyGpu.sort()
            let medFftSteady = fftSteadyGpu[fftSteadyGpu.count / 2]

            // 2. End-to-end FFT convolution (including transforming kernel on-the-fly)
            var fftColdGpu: [Double] = []
            for r in 0..<(warmup + timed) {
                let cmd = queue.makeCommandBuffer()!
                if let enc = cmd.makeComputeCommandEncoder() {
                    encodeFFT2DForwardTransposed(encoder: enc, inBuf: kerPaddedBuf, tmpBuf: tmpBuf, outSpecBuf: kerSpecBuf, twBuf: twBuf, n: n, logN: logN)
                    encodeFFT2DForwardTransposed(encoder: enc, inBuf: imgCompBuf, tmpBuf: tmpBuf, outSpecBuf: specBuf, twBuf: twBuf, n: n, logN: logN)
                    enc.setComputePipelineState(mulPipe)
                    enc.setBuffer(specBuf, offset: 0, index: 0)
                    enc.setBuffer(kerSpecBuf, offset: 0, index: 1)
                    enc.setBytes(&countU32, length: MemoryLayout<UInt32>.stride, index: 2)
                    enc.dispatchThreadgroups(mulGrid, threadsPerThreadgroup: mulTG)
                    encodeIFFT2DFromTransposed(encoder: enc, specBuf: specBuf, tmpBuf: tmpBuf, outBuf: outCompBuf, twBuf: twBuf, n: n, logN: logN)
                    enc.endEncoding()
                }
                cmd.commit(); cmd.waitUntilCompleted()
                let ms = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0
                if r >= warmup && ms > 0 { fftColdGpu.append(ms) }
            }
            fftColdGpu.sort()
            let medFftCold = fftColdGpu[fftColdGpu.count / 2]

            // 3. Direct spatial 2D circular convolution
            var spParams = SpatialParams(n: UInt32(n), mask: UInt32(n - 1), radius: Int32(kDim / 2), kernelDim: UInt32(kDim))
            let spTimed = (n == 1024 && kDim == 31) ? 7 : timed
            let spWarm = (n == 1024 && kDim == 31) ? 2 : warmup
            var spGpu: [Double] = []
            for r in 0..<(spWarm + spTimed) {
                let cmd = queue.makeCommandBuffer()!
                if let enc = cmd.makeComputeCommandEncoder() {
                    enc.setComputePipelineState(spatialPipe)
                    enc.setBuffer(imgRealBuf, offset: 0, index: 0)
                    enc.setBuffer(kerRealBuf, offset: 0, index: 1)
                    enc.setBuffer(outSpatialBuf, offset: 0, index: 2)
                    enc.setBytes(&spParams, length: MemoryLayout<SpatialParams>.stride, index: 3)
                    enc.dispatchThreadgroups(spGrid, threadsPerThreadgroup: spTG)
                    enc.endEncoding()
                }
                cmd.commit(); cmd.waitUntilCompleted()
                let ms = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0
                if r >= spWarm && ms > 0 { spGpu.append(ms) }
            }
            spGpu.sort()
            let medSpatial = spGpu[spGpu.count / 2]

            // Compare FFT convolution output vs Direct Spatial output
            let fftPtr = outCompBuf.contents().bindMemory(to: ComplexF.self, capacity: count)
            let spPtr = outSpatialBuf.contents().bindMemory(to: Float.self, capacity: count)
            var maxAbsErr = 0.0, maxImagErr = 0.0, sumSqErr = 0.0, nanInf = 0
            for i in 0..<count {
                let fRe = fftPtr[i].re
                let fIm = fftPtr[i].im
                let sVal = spPtr[i]
                if fRe.isNaN || fRe.isInfinite || sVal.isNaN || sVal.isInfinite { nanInf += 1 }
                let diff = abs(Double(fRe) - Double(sVal))
                maxAbsErr = max(maxAbsErr, diff)
                maxImagErr = max(maxImagErr, abs(Double(fIm)))
                sumSqErr += diff * diff
            }
            let rmse = sqrt(sumSqErr / Double(count))
            let speedupSteady = medSpatial / medFftSteady
            let speedupCold = medSpatial / medFftCold
            let winner = speedupSteady >= 1.0 ? "fft" : "spatial"

            print(String(format: "[CONV %4dx%-4d K=%2dx%-2d] Spatial=%.3f ms | FFT(steady)=%.3f ms (%.2fx) | FFT(cold)=%.3f ms (%.2fx) | MaxErr=%.3e | RMSE=%.3e | Winner=%@",
                         n, n, kDim, kDim, medSpatial, medFftSteady, speedupSteady, medFftCold, speedupCold, maxAbsErr, rmse, winner))

            if let vdir = exportVerifyDir, n == 256 {
                let fftReal = (0..<count).map { fftPtr[$0].re }
                let spArr = Array(UnsafeBufferPointer(start: spPtr, count: count))
                try fftReal.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: URL(fileURLWithPath: "\(vdir)/conv_fft_256_k\(kDim).bin"))
                try spArr.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: URL(fileURLWithPath: "\(vdir)/conv_spatial_256_k\(kDim).bin"))
            }

            convolveRecords.append([
                "size": "\(n)x\(n)",
                "dim": n,
                "kernel": "\(kDim)x\(kDim)",
                "kernel_dim": kDim,
                "kernel_taps": kDim * kDim,
                "spatial_gpu_ms": round3(medSpatial),
                "fft_steady_gpu_ms": round3(medFftSteady),
                "fft_cold_gpu_ms": round3(medFftCold),
                "speedup_fft_steady_vs_spatial": round2(speedupSteady),
                "speedup_fft_cold_vs_spatial": round2(speedupCold),
                "faster_method_steady": winner,
                "max_abs_err": maxAbsErr,
                "max_imag_residual": maxImagErr,
                "rmse": rmse,
                "nan_or_inf": nanInf
            ])
        }

        return (fftAudit, convolveRecords)
    }
}

// ============================================================================
// MAIN CLI ENTRYPOINT
// ============================================================================

let args = CommandLine.arguments
let cwd = FileManager.default.currentDirectoryPath
var shaderPath = "\(cwd)/shaders/fft_convolve.metal"
var outBenchPath = "\(cwd)/benchmarks.json"
var exportVerifyDir: String? = nil

var i = 1
while i < args.count {
    if args[i] == "--out", i + 1 < args.count {
        outBenchPath = args[i + 1]; i += 2
    } else if args[i] == "--shader", i + 1 < args.count {
        shaderPath = args[i + 1]; i += 2
    } else if args[i] == "--export-verify", i + 1 < args.count {
        exportVerifyDir = args[i + 1]; i += 2
    } else if args[i] == "--benchmark" {
        i += 1
    } else if args[i] == "--help" || args[i] == "-h" {
        print("Usage: ./metal-fft-2d-convolve [--benchmark] [--out benchmarks.json] [--export-verify <dir>]")
        exit(0)
    } else {
        fputs("Unknown argument: \(args[i])\n", stderr)
        exit(2)
    }
}

do {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        fputs("ERROR: No Metal GPU device available.\n", stderr)
        exit(1)
    }
    if let vdir = exportVerifyDir {
        try FileManager.default.createDirectory(atPath: vdir, withIntermediateDirectories: true)
    }
    let engine = try MetalFFTConvolveEngine(device: device, queue: queue, shaderPath: shaderPath)
    let isoFmt = ISO8601DateFormatter()
    isoFmt.formatOptions = [.withInternetDateTime]
    let nowIso = isoFmt.string(from: Date())

    print("=== metal-fft-2d-convolve ===")
    print("GPU: \(device.name) | Timestamp: \(nowIso)")

    var fftAudits: [[String: Any]] = []
    var allConv: [[String: Any]] = []
    var maxParseval = 0.0
    var maxRtErr = 0.0
    var maxConvErr = 0.0
    var totalNan = 0

    for n in [256, 512, 1024] {
        let res = try engine.runSizeSuite(n: n, kernelDims: [7, 15, 31], exportVerifyDir: exportVerifyDir)
        fftAudits.append(res.fftAudit)
        maxParseval = max(maxParseval, (res.fftAudit["parseval_rel_error"] as? Double) ?? 0.0)
        maxRtErr = max(maxRtErr, (res.fftAudit["roundtrip_max_abs_err"] as? Double) ?? 0.0)
        for rec in res.convolveRecords {
            maxConvErr = max(maxConvErr, (rec["max_abs_err"] as? Double) ?? 0.0)
            totalNan += (rec["nan_or_inf"] as? Int) ?? 0
            allConv.append(rec)
        }
    }

    let report: [String: Any] = [
        "benchmark_date": "2026-12-30",
        "timestamp_utc": nowIso,
        "gpu_device": device.name,
        "algorithm": [
            "fft_2d": "In-SLM radix-2 Cooley-Tukey 1D FFT (N/2 threads/TG, 8 KB max SLM) + bank-conflict-free 16x16 tiled complex transpose",
            "fft_convolution": "Frequency-domain complex multiply in transposed layout + inverse 2D FFT (steady-state pre-transformed kernel and cold end-to-end)",
            "spatial_baseline": "Direct non-separable 2D circular convolution with power-of-2 bitmask wrap and FMA accumulation"
        ],
        "fft_audits": fftAudits,
        "convolution_results": allConv,
        "accuracy_summary": [
            "max_parseval_rel_error": maxParseval,
            "max_roundtrip_abs_error": maxRtErr,
            "max_conv_abs_error": maxConvErr,
            "total_nan_or_inf": totalNan
        ]
    ]

    let jsonData = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
    try jsonData.write(to: URL(fileURLWithPath: outBenchPath))
    print("Wrote benchmarks to \(outBenchPath)")

    if totalNan != 0 || maxParseval > 1e-4 || maxRtErr > 1e-4 || maxConvErr > 1e-4 {
        fputs("FAIL: Accuracy thresholds exceeded!\n", stderr)
        exit(1)
    }
} catch {
    fputs("ERROR: \(error)\n", stderr)
    exit(1)
}
