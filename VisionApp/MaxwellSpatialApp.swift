import SwiftUI
import RealityKit
import MaxwellSpatialCore

@main
struct MaxwellSpatialApp: App {
    init() {
        QubitNodeComponent.registerComponent()
        QubitSpringMotionSystem.registerSystem()
    }

    var body: some SwiftUI.Scene {
        WindowGroup {
            SpatialSurfaceCodeVolumeView()
        }
        #if os(visionOS)
        .windowStyle(.volumetric)
        .defaultSize(width: 0.55, height: 0.45, depth: 0.55, in: .meters)
        #endif
    }
}

@MainActor
final class SpatialLatticeViewModel: ObservableObject {
    @Published var qubits: [DataQubitNode] = SurfaceCodeLatticeGeometry.defaultDataQubits()
    @Published var selectedFaultMode: PauliFault = .yCorrelated
    @Published private(set) var report: SpatialDecodeReport?
    @Published private(set) var frameWindow = RollingLatencyWindow(capacity: 90)
    @Published private(set) var lastTappedQubitID: Int?

    private let decoder = SpatialDecoderActor()

    init() {
        Task { await refreshDecode() }
    }

    func injectFault(on qubitID: Int) {
        guard qubits.indices.contains(qubitID) else { return }
        lastTappedQubitID = qubitID
        let current = qubits[qubitID].fault
        qubits[qubitID].fault = (current == selectedFaultMode) ? .none : selectedFaultMode
        Task { await refreshDecode() }
    }

    func injectSampleCorrelatedError() {
        qubits = SurfaceCodeLatticeGeometry.defaultDataQubits()
        qubits[4].fault = .yCorrelated
        qubits[1].fault = .xFlip
        lastTappedQubitID = 4
        Task { await refreshDecode() }
    }

    func clearLattice() {
        qubits = SurfaceCodeLatticeGeometry.defaultDataQubits()
        lastTappedQubitID = nil
        Task { await refreshDecode() }
    }

    private func refreshDecode() async {
        let snapshot = qubits
        let t0 = DispatchTime.now().uptimeNanoseconds
        let decoded = await decoder.decode(qubits: snapshot)
        let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
        frameWindow.record(milliseconds: ms)
        report = decoded
    }
}

struct SpatialSurfaceCodeVolumeView: View {
    @StateObject private var viewModel = SpatialLatticeViewModel()

    var body: some View {
        ZStack(alignment: .bottom) {
            RealityView { content in
                let root = Entity()
                root.name = "LatticeRoot"
                content.add(root)
                rebuildScene(inside: root)
            } update: { content in
                guard let root = content.entities.first(where: { $0.name == "LatticeRoot" }) else { return }
                rebuildScene(inside: root)
            }
            .gesture(
                SpatialTapGesture()
                    .targetedToAnyEntity()
                    .onEnded { value in
                        if let comp = value.entity.components[QubitNodeComponent.self] {
                            viewModel.injectFault(on: comp.qubitID)
                        }
                    }
            )

            hudPanel
                .padding(14)
        }
    }

    private func rebuildScene(inside root: Entity) {
        root.children.removeAll()

        // 1. Render 9 physical data qubits on the bottom plane with collision + hover + spring component
        for qubit in viewModel.qubits {
            let mesh = MeshResource.generateSphere(radius: 0.018)
            let material = SimpleMaterial(color: colorForFault(qubit.fault), roughness: 0.2, isMetallic: true)
            let node = ModelEntity(mesh: mesh, materials: [material])
            node.name = "qubit-\(qubit.id)"
            node.position = qubit.position
            node.components.set(InputTargetComponent())
            node.components.set(CollisionComponent(shapes: [.generateSphere(radius: 0.024)]))
            #if os(visionOS)
            node.components.set(HoverEffectComponent())
            #endif

            let pulseScale: Float = (viewModel.lastTappedQubitID == qubit.id) ? 1.32 : 1.0
            var comp = QubitNodeComponent(qubitID: qubit.id, initialScale: pulseScale)
            comp.spring.targetScale = (qubit.fault == .none) ? 1.0 : 1.14
            node.components.set(comp)
            root.addChild(node)
        }

        guard let report = viewModel.report else { return }

        // 2. Render 24 space-time syndrome detectors across 3 measurement rounds
        for detector in report.detectors {
            let radius: Float = detector.triggered ? 0.012 : 0.006
            let mesh = MeshResource.generateBox(size: radius * 2, cornerRadius: 0.003)
            let color: SimpleMaterial.Color = detector.triggered
                ? (detector.basis == .zBasis ? .systemOrange : .systemCyan)
                : .gray.withAlphaComponent(0.25)
            let entity = ModelEntity(mesh: mesh, materials: [SimpleMaterial(color: color, isMetallic: false)])
            entity.position = detector.position
            root.addChild(entity)
        }

        // 3. Render 3D quaternion-oriented cylinder syndrome chains matched by the decoder
        for chain in report.matchedChains {
            let mesh = MeshResource.generateCylinder(height: max(chain.length, 0.005), radius: 0.0035)
            let mat = SimpleMaterial(color: .systemYellow, roughness: 0.15, isMetallic: false)
            let link = ModelEntity(mesh: mesh, materials: [mat])
            link.position = chain.midpoint
            link.orientation = chain.orientation
            root.addChild(link)
        }
    }

    private var hudPanel: some View {
        VStack(spacing: 8) {
            if let report = viewModel.report {
                HStack(spacing: 14) {
                    Text("Detectors: \(report.triggeredCount)/24")
                    Text("MWPM Z_L: \(report.mwpmLogicalZFlip ? "FLIP" : "OK")")
                    Text(String(format: "Neural Z_L: %@ (%.0f%%)",
                                report.neuralLogicalZFlip ? "FLIP" : "OK",
                                report.neuralFlipConfidence * 100))
                    Text(String(format: "%.0f us (%@)",
                                report.decodeMicroseconds,
                                report.usedMetalKernel ? "Metal" : "SIMD"))
                }
                .font(.caption.monospacedDigit())
            }

            HStack(spacing: 10) {
                Picker("Fault", selection: $viewModel.selectedFaultMode) {
                    ForEach([PauliFault.xFlip, .zFlip, .yCorrelated], id: \.self) { mode in
                        Text(mode.displayName).tag(mode)
                    }
                }
                .pickerStyle(.segmented)
                .frame(maxWidth: 320)

                Button("Sample Y Chain") {
                    viewModel.injectSampleCorrelatedError()
                }
                .buttonStyle(.borderedProminent)

                Button("Reset") {
                    viewModel.clearLattice()
                }
                .buttonStyle(.bordered)
            }
        }
        .padding(12)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16))
    }

    private func colorForFault(_ fault: PauliFault) -> SimpleMaterial.Color {
        switch fault {
        case .none: return .white
        case .xFlip: return .systemRed
        case .zFlip: return .systemBlue
        case .yCorrelated: return .systemPurple
        }
    }
}
