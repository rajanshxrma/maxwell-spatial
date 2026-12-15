import Foundation
import os
import simd
#if canImport(Metal)
import Metal
#endif

public enum SpatialFrameProfiler {
    public static let subsystem = "com.rajansharma.maxwellspatial"
    public static let signposter = OSSignposter(subsystem: subsystem, category: "render-decode")

    /// Apple Vision Pro 90 Hz target frame budget (11.11 milliseconds).
    public static let targetFrameMilliseconds: Double = 1000.0 / 90.0
}

public struct RollingLatencyWindow: Sendable {
    public let capacity: Int
    private var samplesMs: [Double] = []

    public init(capacity: Int = 90) {
        self.capacity = max(4, capacity)
    }

    public mutating func record(milliseconds: Double) {
        if samplesMs.count == capacity {
            samplesMs.removeFirst()
        }
        samplesMs.append(max(0, milliseconds))
    }

    public var p50Milliseconds: Double {
        percentile(0.50)
    }

    public var p95Milliseconds: Double {
        percentile(0.95)
    }

    public var isWithin90HzBudget: Bool {
        p95Milliseconds <= SpatialFrameProfiler.targetFrameMilliseconds
    }

    private func percentile(_ q: Double) -> Double {
        guard !samplesMs.isEmpty else { return 0 }
        let sorted = samplesMs.sorted()
        let idx = min(sorted.count - 1, max(0, Int(Double(sorted.count - 1) * q)))
        return sorted[idx]
    }
}

/// Runtime-compiled Metal Shading Language kernel that evaluates spatial inverse-distance attention weights
/// across the 24 space-time surface-code detectors, falling back deterministically to SIMD on headless CI.
public final class MetalSyndromeAccelerator: @unchecked Sendable {
    #if canImport(Metal)
    private let device: MTLDevice?
    private let commandQueue: MTLCommandQueue?
    private let pipeline: MTLComputePipelineState?
    #endif

    private static let shaderSource = """
    #include <metal_stdlib>
    using namespace metal;

    kernel void detector_spatial_coupling(
        device const float* mask [[buffer(0)]],
        device const float4* positions [[buffer(1)]],
        device float* rowSums [[buffer(2)]],
        constant uint& count [[buffer(3)]],
        uint gid [[thread_position_in_grid]]
    ) {
        if (gid >= count) return;
        if (mask[gid] < 0.5f) {
            rowSums[gid] = 0.0f;
            return;
        }
        float3 p0 = positions[gid].xyz;
        float acc = 0.12f;
        for (uint j = 0; j < count; ++j) {
            if (j != gid && mask[j] >= 0.5f) {
                float d = distance(p0, positions[j].xyz);
                acc += 0.045f / max(d, 0.03f);
            }
        }
        rowSums[gid] = acc;
    }
    """

    public init() {
        #if canImport(Metal)
        let dev = MTLCreateSystemDefaultDevice()
        self.device = dev
        self.commandQueue = dev?.makeCommandQueue()
        if let dev,
           let library = try? dev.makeLibrary(source: Self.shaderSource, options: nil),
           let fn = library.makeFunction(name: "detector_spatial_coupling"),
           let state = try? dev.makeComputePipelineState(function: fn) {
            self.pipeline = state
        } else {
            self.pipeline = nil
        }
        #endif
    }

    public func scoreCorrelatedSyndrome(mask: [Float], positions: [SIMD3<Float>]) -> (score: Float, usedMetal: Bool) {
        let n = min(mask.count, positions.count)
        guard n > 0 else { return (0, false) }

        #if canImport(Metal)
        if let dev = device,
           let queue = commandQueue,
           let pipe = pipeline {
            var paddedPositions = positions.prefix(n).map { SIMD4<Float>($0.x, $0.y, $0.z, 0) }
            var localMask = Array(mask.prefix(n))
            var countU32 = UInt32(n)

            if let maskBuf = dev.makeBuffer(bytes: &localMask, length: n * MemoryLayout<Float>.stride, options: .storageModeShared),
               let posBuf = dev.makeBuffer(bytes: &paddedPositions, length: n * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared),
               let outBuf = dev.makeBuffer(length: n * MemoryLayout<Float>.stride, options: .storageModeShared),
               let cmd = queue.makeCommandBuffer(),
               let enc = cmd.makeComputeCommandEncoder() {
                enc.setComputePipelineState(pipe)
                enc.setBuffer(maskBuf, offset: 0, index: 0)
                enc.setBuffer(posBuf, offset: 0, index: 1)
                enc.setBuffer(outBuf, offset: 0, index: 2)
                enc.setBytes(&countU32, length: MemoryLayout<UInt32>.stride, index: 3)

                let width = min(pipe.maxTotalThreadsPerThreadgroup, max(1, n))
                enc.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
                enc.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()

                let ptr = outBuf.contents().bindMemory(to: Float.self, capacity: n)
                var total: Float = 0
                for i in 0..<n { total += ptr[i] }
                return (total * 0.5, true)
            }
        }
        #endif

        return (Self.cpuFallbackScore(mask: mask, positions: positions, count: n), false)
    }

    public static func cpuFallbackScore(mask: [Float], positions: [SIMD3<Float>], count: Int) -> Float {
        var total: Float = 0
        for i in 0..<count where mask[i] >= 0.5 {
            var acc: Float = 0.12
            for j in 0..<count where j != i && mask[j] >= 0.5 {
                let d = simd_distance(positions[i], positions[j])
                acc += 0.045 / max(d, 0.03)
            }
            total += acc
        }
        return total * 0.5
    }
}
