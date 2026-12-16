import Foundation
import RealityKit
import MaxwellSpatialCore

public struct QubitNodeComponent: Component, Codable, Sendable {
    public var qubitID: Int
    public var spring: SpatialSpringState

    public init(qubitID: Int, initialScale: Float = 1.0) {
        self.qubitID = qubitID
        self.spring = SpatialSpringState(initialScale: initialScale)
    }
}

/// RealityKit ECS System advancing under-damped spring motion at 90 Hz on pinched/hovered spatial qubit entities.
public final class QubitSpringMotionSystem: System {
    private static let query = EntityQuery(where: .has(QubitNodeComponent.self))

    public required init(scene: RealityKit.Scene) {}

    public func update(context: SceneUpdateContext) {
        let dt = Float(context.deltaTime)
        for entity in context.entities(matching: Self.query, updatingSystemWhen: .rendering) {
            guard var comp = entity.components[QubitNodeComponent.self] else { continue }
            comp.spring.step(dt: dt)
            let s = comp.spring.currentScale
            entity.scale = SIMD3<Float>(repeating: s)
            entity.components.set(comp)
        }
    }
}
