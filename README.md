# maxwell-spatial

Interactive visionOS volumetric Companion for [maxwell](https://github.com/rajanshxrma/maxwell) built with Swift 6, SwiftUI, RealityKit, and Metal. Renders a 3D rotated `d = 3` surface-code quantum memory lattice (9 data qubits and 24 space-time syndrome detectors across 3 rounds) inside a floating volumetric window so you can pinch physical qubits to inject `X`, `Z`, or correlated `Y` faults and compare a greedy nearest-pair matching against a hand-tuned syndrome score in real time.

## Architecture

- **Volumetric RealityKit ECS (`VisionApp/`)**: Registers `QubitNodeComponent` and `QubitSpringMotionSystem` (`RealityKit.System`) to drive damped harmonic spring motion on spatial gaze hover and `SpatialTapGesture` pinch input, orienting 3D cylinder syndrome chains between triggered detectors via `simd_quatf` quaternions.
- **Actor-isolated spatial decoding (`Sources/MaxwellSpatialCore/SurfaceCodeSpatialEngine.swift`)**: `SpatialDecoderActor` runs syndrome extraction, 3D basis-aware pairing, and correlated-fault scoring off the main thread under Swift 6 strict concurrency (`SWIFT_STRICT_CONCURRENCY = complete`).
- **Metal compute coupling kernel (`MetalSyndromeAccelerator.swift`)**: Dispatches an inline Metal Shading Language (`detector_spatial_coupling`) compute kernel on Apple Silicon unified memory to evaluate inverse-distance detector couplings, with a deterministic SIMD fallback for headless CI runners.
- **90 Hz frame budget telemetry (`RollingLatencyWindow`)**: Instruments decode intervals with `OSSignposter` and tracks rolling `p50` / `p95` latencies against Apple Vision Pro's `11.11 ms` (90 Hz) frame budget.

## Build & Test

```bash
# Run geometry, quaternion orientation, spring physics, Metal/SIMD decode, and 90 Hz budget unit tests
swift test

# Build the visionOS volumetric application target
xcodebuild -project MaxwellSpatial.xcodeproj \
  -scheme MaxwellSpatialApp \
  -sdk xros \
  -destination 'generic/platform=visionOS' \
  CODE_SIGNING_ALLOWED=NO build
```

If this helped you, starring the repo is the easiest way to help others find it.
