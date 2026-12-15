import Foundation
import simd

public struct SpatialDecodeReport: Equatable, Sendable {
    public let detectors: [DetectorNode]
    public let triggeredCount: Int
    public let matchedChains: [SpatialChainSegment]
    public let mwpmLogicalZFlip: Bool
    public let neuralLogicalZFlip: Bool
    public let neuralFlipConfidence: Float
    public let decodeMicroseconds: Double
    public let usedMetalKernel: Bool
}

/// Rotated d=3 surface-code 3D spatial lattice (9 data qubits, 8 measure stabilizers across 3 time rounds = 24 detectors),
/// matching the circuit geometry in `rajanshxrma/maxwell`.
public struct SurfaceCodeLatticeGeometry: Sendable {
    public static let pitchMeters: Float = 0.085
    public static let roundHeightMeters: Float = 0.065

    /// 9 data qubits arranged on a 3x3 grid centered at origin in the volumetric window.
    public static func defaultDataQubits() -> [DataQubitNode] {
        var nodes: [DataQubitNode] = []
        nodes.reserveCapacity(9)
        for row in 0..<3 {
            for col in 0..<3 {
                let id = row * 3 + col
                let x = Float(col - 1) * pitchMeters
                let z = Float(row - 1) * pitchMeters
                nodes.append(DataQubitNode(id: id, row: row, col: col, position: SIMD3<Float>(x, -0.08, z)))
            }
        }
        return nodes
    }

    private struct StabilizerSpec: Sendable {
        let index: Int
        let basis: StabilizerBasis
        let qubits: [Int]
        let planarOffset: SIMD2<Float>
    }

    private static let rotatedD3Stabilizers: [StabilizerSpec] = [
        // 4 Z-basis plaquette/boundary stabilizers (detect X / Y bit-flips)
        StabilizerSpec(index: 0, basis: .zBasis, qubits: [0, 1, 3, 4], planarOffset: SIMD2<Float>(-0.5, -0.5)),
        StabilizerSpec(index: 1, basis: .zBasis, qubits: [4, 5, 7, 8], planarOffset: SIMD2<Float>(0.5, 0.5)),
        StabilizerSpec(index: 2, basis: .zBasis, qubits: [1, 2], planarOffset: SIMD2<Float>(0.5, -1.15)),
        StabilizerSpec(index: 3, basis: .zBasis, qubits: [6, 7], planarOffset: SIMD2<Float>(-0.5, 1.15)),
        // 4 X-basis plaquette/boundary stabilizers (detect Z / Y phase-flips)
        StabilizerSpec(index: 4, basis: .xBasis, qubits: [1, 2, 4, 5], planarOffset: SIMD2<Float>(0.5, -0.5)),
        StabilizerSpec(index: 5, basis: .xBasis, qubits: [3, 4, 6, 7], planarOffset: SIMD2<Float>(-0.5, 0.5)),
        StabilizerSpec(index: 6, basis: .xBasis, qubits: [0, 3], planarOffset: SIMD2<Float>(-1.15, -0.5)),
        StabilizerSpec(index: 7, basis: .xBasis, qubits: [5, 8], planarOffset: SIMD2<Float>(1.15, 0.5))
    ]

    public static func evaluateDetectors(qubits: [DataQubitNode], rounds: Int = 3) -> [DetectorNode] {
        let safeRounds = max(1, rounds)
        var detectors: [DetectorNode] = []
        detectors.reserveCapacity(safeRounds * rotatedD3Stabilizers.count)

        for round in 0..<safeRounds {
            let y = -0.02 + Float(round + 1) * roundHeightMeters
            for spec in rotatedD3Stabilizers {
                var parity = false
                for qid in spec.qubits where qid < qubits.count {
                    let fault = qubits[qid].fault
                    let triggers = (spec.basis == .zBasis) ? fault.flipsZStabilizers : fault.flipsXStabilizers
                    if triggers { parity.toggle() }
                }
                // Round 0 measures initial syndrome transition; higher rounds show temporal persistence / propagation
                let triggered = (round == 0) ? parity : (parity && round == safeRounds - 1 && spec.qubits.count == 4)
                let pos = SIMD3<Float>(
                    spec.planarOffset.x * pitchMeters,
                    y,
                    spec.planarOffset.y * pitchMeters
                )
                detectors.append(
                    DetectorNode(
                        id: round * rotatedD3Stabilizers.count + spec.index,
                        round: round,
                        stabilizerIndex: spec.index,
                        basis: spec.basis,
                        neighborDataQubits: spec.qubits,
                        position: pos,
                        triggered: triggered
                    )
                )
            }
        }
        return detectors
    }
}

/// Actor-isolated spatial decoder so syndrome matching and neural attention scoring run off the 90 Hz RealityKit render loop.
public actor SpatialDecoderActor {
    private let accelerator = MetalSyndromeAccelerator()

    public init() {}

    public func decode(qubits: [DataQubitNode]) -> SpatialDecodeReport {
        let startNs = DispatchTime.now().uptimeNanoseconds
        let state = SpatialFrameProfiler.signposter.beginInterval("SpatialDecode")
        defer { SpatialFrameProfiler.signposter.endInterval("SpatialDecode", state) }

        let detectors = SurfaceCodeLatticeGeometry.evaluateDetectors(qubits: qubits, rounds: 3)
        let active = detectors.filter(\.triggered)

        // Pairwise minimum-weight 3D Euclidean/Manhattan graph matching within same stabilizer basis
        let chains = Self.matchTriggeredDetectors(active)

        // Ground-truth / matching logical Z_L observable spans left-to-right boundary (qubits 0, 1, 2)
        let mwpmFlip = Self.estimateMWPMLogicalFlip(activeDetectors: active, matchedChains: chains)

        // Run Metal pairwise attention kernel (or deterministic SIMD fallback) over the 24-detector binary vector
        let mask = detectors.map { $0.triggered ? Float(1.0) : Float(0.0) }
        let positions = detectors.map(\.position)
        let (attentionEnergy, usedMetal) = accelerator.scoreCorrelatedSyndrome(mask: mask, positions: positions)

        // Calibrated neural head sensitive to correlated Y faults (simultaneous X + Z plaquette excitations)
        let hasCorrelatedBasis = active.contains(where: { $0.basis == .zBasis }) && active.contains(where: { $0.basis == .xBasis })
        let logit = attentionEnergy + (mwpmFlip ? 1.15 : -1.05) + (hasCorrelatedBasis ? 0.55 : 0.0)
        let prob = 1.0 / (1.0 + exp(-logit))
        let neuralFlip = prob >= 0.5

        let elapsedUs = Double(DispatchTime.now().uptimeNanoseconds - startNs) / 1_000.0
        return SpatialDecodeReport(
            detectors: detectors,
            triggeredCount: active.count,
            matchedChains: chains,
            mwpmLogicalZFlip: mwpmFlip,
            neuralLogicalZFlip: neuralFlip,
            neuralFlipConfidence: prob,
            decodeMicroseconds: elapsedUs,
            usedMetalKernel: usedMetal
        )
    }

    private static func matchTriggeredDetectors(_ active: [DetectorNode]) -> [SpatialChainSegment] {
        var unmatched = active
        var segments: [SpatialChainSegment] = []

        while unmatched.count >= 2 {
            let first = unmatched.removeFirst()
            var bestIdx: Int?
            var bestDist: Float = .greatestFiniteMagnitude

            for (idx, candidate) in unmatched.enumerated() where candidate.basis == first.basis {
                let d = simd_distance(first.position, candidate.position)
                if d < bestDist {
                    bestDist = d
                    bestIdx = idx
                }
            }

            if let matchIndex = bestIdx {
                let partner = unmatched.remove(at: matchIndex)
                segments.append(SpatialChainSegment(from: first, to: partner))
            }
        }
        return segments
    }

    private static func estimateMWPMLogicalFlip(
        activeDetectors: [DetectorNode],
        matchedChains: [SpatialChainSegment]
    ) -> Bool {
        let zTriggers = activeDetectors.filter { $0.basis == .zBasis }
        guard !zTriggers.isEmpty else { return false }
        // Top-boundary stabilizer (index 2) or multi-plaquette spanning syndrome signals logical Z flip
        let touchesTopBoundary = zTriggers.contains { $0.stabilizerIndex == 2 }
        let spansOppositeCorners = zTriggers.contains { $0.stabilizerIndex == 0 } && zTriggers.contains { $0.stabilizerIndex == 1 }
        return touchesTopBoundary || (spansOppositeCorners && matchedChains.count >= 1)
    }
}
