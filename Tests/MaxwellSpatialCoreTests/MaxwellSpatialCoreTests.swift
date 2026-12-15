import XCTest
import simd
@testable import MaxwellSpatialCore

final class MaxwellSpatialCoreTests: XCTestCase {
    func testRotatedD3GeometryProduces9QubitsAnd24SpaceTimeDetectors() {
        let qubits = SurfaceCodeLatticeGeometry.defaultDataQubits()
        XCTAssertEqual(qubits.count, 9)

        let detectors = SurfaceCodeLatticeGeometry.evaluateDetectors(qubits: qubits, rounds: 3)
        XCTAssertEqual(detectors.count, 24)
        XCTAssertTrue(detectors.allSatisfy { !$0.triggered })
    }

    func testCorrelatedYFaultExcitesBothXAndZBasisStabilizers() async {
        var qubits = SurfaceCodeLatticeGeometry.defaultDataQubits()
        // Center data qubit (id 4) participates in both X and Z bulk plaquettes
        qubits[4].fault = .yCorrelated

        let actor = SpatialDecoderActor()
        let report = await actor.decode(qubits: qubits)

        XCTAssertGreaterThanOrEqual(report.triggeredCount, 4)
        let activeBases = Set(report.detectors.filter(\.triggered).map(\.basis))
        XCTAssertTrue(activeBases.contains(.xBasis))
        XCTAssertTrue(activeBases.contains(.zBasis))
        XCTAssertGreaterThan(report.matchedChains.count, 0)
    }

    func testSpatialChainQuaternionRotatesUnitYOntoSegmentDirection() {
        let a = DetectorNode(
            id: 0,
            round: 0,
            stabilizerIndex: 0,
            basis: .zBasis,
            neighborDataQubits: [0, 1],
            position: SIMD3<Float>(-0.08, 0.04, -0.05),
            triggered: true
        )
        let b = DetectorNode(
            id: 9,
            round: 1,
            stabilizerIndex: 1,
            basis: .zBasis,
            neighborDataQubits: [4, 5],
            position: SIMD3<Float>(0.08, 0.12, 0.07),
            triggered: true
        )
        let seg = SpatialChainSegment(from: a, to: b)
        let rotatedUp = seg.orientation.act(SIMD3<Float>(0, 1, 0))
        let expectedDir = simd_normalize(b.position - a.position)

        XCTAssertEqual(simd_distance(rotatedUp, expectedDir), 0, accuracy: 1e-4)
        XCTAssertEqual(seg.length, simd_distance(a.position, b.position), accuracy: 1e-5)
    }

    func testUnderDampedSpringConvergesToTargetScale() {
        var spring = SpatialSpringState(initialScale: 1.35)
        spring.targetScale = 1.0
        for _ in 0..<90 {
            spring.step(dt: 1.0 / 90.0)
        }
        XCTAssertEqual(spring.currentScale, 1.0, accuracy: 0.01)
    }

    func testRollingLatencyWindowEnforces90HzVisionOSBudget() {
        var window = RollingLatencyWindow(capacity: 20)
        for _ in 0..<18 { window.record(milliseconds: 6.4) }
        window.record(milliseconds: 9.8)
        XCTAssertTrue(window.isWithin90HzBudget)

        for _ in 0..<10 { window.record(milliseconds: 14.5) }
        XCTAssertFalse(window.isWithin90HzBudget)
    }
}
