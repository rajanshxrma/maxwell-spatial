import Foundation
import simd

public enum PauliFault: String, Codable, Sendable, CaseIterable {
    case none
    case xFlip
    case zFlip
    case yCorrelated

    public var flipsZStabilizers: Bool {
        self == .xFlip || self == .yCorrelated
    }

    public var flipsXStabilizers: Bool {
        self == .zFlip || self == .yCorrelated
    }

    public var displayName: String {
        switch self {
        case .none: return "Clean"
        case .xFlip: return "X Bit-Flip"
        case .zFlip: return "Z Phase-Flip"
        case .yCorrelated: return "Y Correlated"
        }
    }
}

public enum StabilizerBasis: String, Codable, Sendable {
    case xBasis
    case zBasis
}

public struct DataQubitNode: Equatable, Sendable, Identifiable {
    public let id: Int
    public let row: Int
    public let col: Int
    public let position: SIMD3<Float>
    public var fault: PauliFault

    public init(id: Int, row: Int, col: Int, position: SIMD3<Float>, fault: PauliFault = .none) {
        self.id = id
        self.row = row
        self.col = col
        self.position = position
        self.fault = fault
    }
}

public struct DetectorNode: Equatable, Sendable, Identifiable {
    public let id: Int
    public let round: Int
    public let stabilizerIndex: Int
    public let basis: StabilizerBasis
    public let neighborDataQubits: [Int]
    public let position: SIMD3<Float>
    public let triggered: Bool
}

/// 3D spatial link orientation between two triggered detectors for RealityKit cylinder entities.
public struct SpatialChainSegment: Equatable, Sendable, Identifiable {
    public let id: String
    public let fromDetector: Int
    public let toDetector: Int
    public let midpoint: SIMD3<Float>
    public let length: Float
    public let orientation: simd_quatf

    public init(from a: DetectorNode, to b: DetectorNode) {
        self.id = "\(min(a.id, b.id))-\(max(a.id, b.id))"
        self.fromDetector = a.id
        self.toDetector = b.id
        self.midpoint = (a.position + b.position) * 0.5
        let delta = b.position - a.position
        let dist = simd_length(delta)
        self.length = dist
        if dist > 1e-5 {
            let dir = delta / dist
            let up = SIMD3<Float>(0, 1, 0)
            if abs(simd_dot(up, dir) + 1.0) < 1e-4 {
                self.orientation = simd_quatf(angle: .pi, axis: SIMD3<Float>(1, 0, 0))
            } else {
                self.orientation = simd_quatf(from: up, to: dir)
            }
        } else {
            self.orientation = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        }
    }
}

/// Critically / under-damped 3D harmonic spring state for tactile spatial pinch & gaze hover motion.
public struct SpatialSpringState: Codable, Equatable, Sendable {
    public var currentScale: Float
    public var velocity: Float
    public var targetScale: Float

    public init(initialScale: Float = 1.0) {
        self.currentScale = initialScale
        self.velocity = 0
        self.targetScale = initialScale
    }

    public mutating func step(dt: Float, stiffness: Float = 240.0, damping: Float = 22.0) {
        let clampedDt = min(max(dt, 0.0001), 0.05)
        let displacement = currentScale - targetScale
        let acceleration = (-stiffness * displacement) - (damping * velocity)
        velocity += acceleration * clampedDt
        currentScale += velocity * clampedDt
    }
}
