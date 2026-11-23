// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "Gemmbeddings",
    platforms: [.iOS(.v18), .macOS(.v15)],
    products: [
        .library(name: "Gemmbeddings", targets: ["Gemmbeddings"]),
    ],
    targets: [
        .target(name: "Gemmbeddings"),
        .testTarget(
            name: "GemmbeddingsTests",
            dependencies: ["Gemmbeddings"],
            resources: [.copy("Fixtures")]
        ),
    ],
    swiftLanguageModes: [.v6]
)
