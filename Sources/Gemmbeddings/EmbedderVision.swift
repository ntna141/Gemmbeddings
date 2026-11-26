@preconcurrency import CoreGraphics
@preconcurrency import CoreML
import Foundation
import ImageIO

public enum ImageDetail: Sendable, Hashable, CaseIterable {
    case auto
    case low
    case medium
    case standard
    case high
    case maximum

    public static let budgets = [70, 140, 280, 560, 1120]

    public var tokens: Int? {
        switch self {
        case .auto: nil
        case .low: 70
        case .medium: 140
        case .standard: 280
        case .high: 560
        case .maximum: 1120
        }
    }

    public func tokens(width: Int, height: Int) -> Int {
        if let tokens { return tokens }
        let pixels = width * height
        return Self.budgets.first { $0 * 9 * 16 * 16 >= pixels } ?? Self.budgets.last!
    }
}

public enum Capability: Sendable, Hashable {
    case queries
    case documents
    case documentsUpTo(Int)
    case images
    case audio

    var component: ModelStore.Component {
        switch self {
        case .queries, .documents, .documentsUpTo: .text
        case .images: .vision
        case .audio: .audio
        }
    }
}

public enum Part: Sendable {
    case text(String)
    case image(CGImage)
    case imageFile(URL)
    case pdfPage(URL, page: Int)
    case audio([Float], sampleRate: Double)
    case audioFile(URL)
}

enum ImageInput: Sendable {
    case image(CGImage)
    case file(URL)
    case pdfPage(URL, index: Int, pixels: Int)

    func decode() throws -> CGImage {
        switch self {
        case .image(let image): image
        case .file(let url): try ImageSource.image(at: url)
        case .pdfPage(let url, let index, let pixels): try ImageSource.pdfPage(at: url, index: index, pixels: pixels)
        }
    }

    func pixelSize() -> (width: Int, height: Int)? {
        switch self {
        case .image(let image):
            return (image.width, image.height)
        case .file(let url):
            guard let source = CGImageSourceCreateWithURL(url as CFURL, [kCGImageSourceShouldCache: false] as CFDictionary),
                  let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
                  let width = properties[kCGImagePropertyPixelWidth] as? Int,
                  let height = properties[kCGImagePropertyPixelHeight] as? Int
            else { return nil }
            let orientation = properties[kCGImagePropertyOrientation] as? Int ?? 1
            return (5...8).contains(orientation) ? (height, width) : (width, height)
        case .pdfPage(let url, let index, let pixels):
            guard let document = CGPDFDocument(url as CFURL), let page = document.page(at: index + 1) else { return nil }
            let box = page.getBoxRect(.cropBox)
            let scale = (Double(pixels) / Double(box.width * box.height)).squareRoot()
            return (max(Int((box.width * scale).rounded()), 1), max(Int((box.height * scale).rounded()), 1))
        }
    }
}

struct AudioAssets: Sendable {
    let modelURL: URL
    let frames: Int
    let filters: MelFilters
}

struct VisionAssets: Sendable {
    let modelURL: URL
    let budgets: [Int]
    let positions: PositionTable
}

extension Embedder {
    static let beginImage: Int32 = 255_999
    static let endImage: Int32 = 258_882
    static let visionModel = "vision"
    static let audioModel = "audio"
    static let beginAudio: Int32 = 256_000
    static let endAudio: Int32 = 258_883
    static let audioFrames = 3000

    @concurrent public func load(_ capability: Capability) async throws {
        if capability == .images {
            let assets = try await visionAssets()
            try await loadModels([(Self.visionModel, assets.modelURL, nil, visionComputeUnits)])
        }
        if capability == .audio {
            let assets = try await audioAssets()
            try await loadModels([(Self.audioModel, assets.modelURL, nil, audioComputeUnits)])
        }
        try await load(textFunctions(for: capability))
        state.withLock { _ = $0.capabilities.insert(capability) }
    }

    public func unload(_ capability: Capability) {
        let remaining = state.withLock { state in
            state.capabilities.remove(capability)
            return state.capabilities
        }
        let kept = Set(remaining.flatMap(textFunctions(for:)))
        var names = textFunctions(for: capability).filter { !kept.contains($0) }
        if capability == .images { names.append(Self.visionModel) }
        if capability == .audio { names.append(Self.audioModel) }
        unload(names)
    }

    public func isLoaded(_ capability: Capability) -> Bool {
        state.withLock { $0.capabilities.contains(capability) }
    }

    func textFunctions(for capability: Capability) -> [String] {
        Self.textFunctions(for: capability, among: functions)
    }

    static func textFunctions(for capability: Capability, among functions: [Manifest.Function]) -> [String] {
        func fitting(_ tokens: Int) -> String {
            (functions.first { $0.tokens >= tokens } ?? functions.last!).name
        }
        switch capability {
        case .queries:
            return [functions[0].name]
        case .documents:
            return functions.map(\.name)
        case .documentsUpTo(let tokens):
            return [fitting(tokens)]
        case .audio:
            let needed = [5, 10, 20, 30].map { seconds in
                fitting(AudioFeatures.tokens(frames: AudioFeatures.validFrames(samples: seconds * 16_000)) + 4)
            }
            return Array(Set(needed)).sorted()
        case .images:
            return Array(Set(ImageDetail.budgets.map { fitting($0 + 4) })).sorted()
        }
    }

    func audioAssets() async throws -> AudioAssets {
        if let assets = audio.withLock({ $0 }) { return assets }
        guard ModelStore.isInstalled(.audio, in: directory) else { throw GemmbeddingsError.notInstalled("audio") }
        let folder = ModelStore.Component.audio.directory(in: directory)
        try await ModelStore.prepare(.audio, directory: folder)
        let manifest = try Manifest(contentsOf: folder.appendingPathComponent(Manifest.fileName))
        guard let frames = manifest.frames else { throw GemmbeddingsError.invalidAsset("audio manifest has no frames") }
        let assets = AudioAssets(
            modelURL: ModelStore.compiledURL(.audio, in: folder), frames: frames,
            filters: try MelFilters(url: folder.appendingPathComponent(ModelStore.melFile)))
        audio.withLock { $0 = assets }
        return assets
    }

    func visionAssets() async throws -> VisionAssets {
        if let assets = vision.withLock({ $0 }) { return assets }
        guard ModelStore.isInstalled(.vision, in: directory) else { throw GemmbeddingsError.notInstalled("vision") }
        let folder = ModelStore.Component.vision.directory(in: directory)
        try await ModelStore.prepare(.vision, directory: folder)
        let manifest = try Manifest(contentsOf: folder.appendingPathComponent(Manifest.fileName))
        guard let rows = manifest.positionRows, let budgets = manifest.budgets else {
            throw GemmbeddingsError.invalidAsset("vision manifest has no positionRows or budgets")
        }
        let assets = VisionAssets(
            modelURL: ModelStore.compiledURL(.vision, in: folder), budgets: budgets,
            positions: try PositionTable(url: folder.appendingPathComponent(ModelStore.positionsFile), rows: rows))
        vision.withLock { $0 = assets }
        return assets
    }
}
