// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "MaxwellSpatialCore",
    platforms: [
        .visionOS(.v2),
        .macOS(.v14),
        .iOS(.v17)
    ],
    products: [
        .library(name: "MaxwellSpatialCore", targets: ["MaxwellSpatialCore"])
    ],
    targets: [
        .target(
            name: "MaxwellSpatialCore",
            path: "Sources/MaxwellSpatialCore"
        ),
        .testTarget(
            name: "MaxwellSpatialCoreTests",
            dependencies: ["MaxwellSpatialCore"],
            path: "Tests/MaxwellSpatialCoreTests"
        )
    ]
)
