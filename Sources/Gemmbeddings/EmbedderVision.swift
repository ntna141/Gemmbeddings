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

    public func tokens(width: Int, height: Int, maxBudget: Int? = nil) -> Int {
        if let tokens { return tokens }
        let pixels = width * height
        let allowed = maxBudget.map { cap in Self.budgets.filter { $0 <= cap } } ?? Self.budgets
        let candidates = allowed.isEmpty ? [Self.budgets[0]] : allowed
        return candidates.first { $0 * 9 * 16 * 16 >= pixels } ?? candidates.last!
    }
}

public enum Capability: Sendable, Hashable {
    case queries
    case documents
    case documentsUpTo(Int)
    case images
    case imagesUpTo(ImageDetail)
    case audio

    var component: ModelStore.Component {
        switch self {
        case .queries, .documents, .documentsUpTo: .text
        case .images, .imagesUpTo: .vision
        case .audio: .audio
        }
    }
}

public enum Part: Sendable {
    case text(String)
    case image(CGImage)
    case imageFile(URL)
    case imageData(Data)
    case pdfPage(URL, page: Int)
    case audio([Float], sampleRate: Double)
    case audioFile(URL)
}

enum ImageInput: Sendable {
    case image(CGImage)
    case file(URL)
    case data(Data)
    case pdfPage(URL, index: Int, pixels: Int)

    func decode() throws -> CGImage {
        switch self {
        case .image(let image): image
        case .file(let url): try ImageSource.image(at: url)
        case .data(let data): try ImageSource.image(data: data)
        case .pdfPage(let url, let index, let pixels): try ImageSource.pdfPage(at: url, index: index, pixels: pixels)
        }
    }

    func pixelSize() -> (width: Int, height: Int)? {
        switch self {
        case .image(let image):
            return (image.width, image.height)
        case .file(let url):
            guard let source = CGImageSourceCreateWithURL(url as CFURL, [kCGImageSourceShouldCache: false] as CFDictionary)
            else { return nil }
            return ImageSource.pixelSize(of: source)
        case .data(let data):
            guard let source = CGImageSourceCreateWithData(data as CFData, [kCGImageSourceShouldCache: false] as CFDictionary)
            else { return nil }
            return ImageSource.pixelSize(of: source)
        case .pdfPage(let url, let index, let pixels):
            guard let document = CGPDFDocument(url as CFURL), let page = document.page(at: index + 1) else { return nil }
            let box = page.getBoxRect(.cropBox)
            guard box.width > 0, box.height > 0 else { return nil }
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
    let budgetURLs: [Int: URL]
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
        try await load([capability])
    }

    @concurrent public func load(_ capabilities: [Capability]) async throws {
        try await withUse { try await self.loadCapabilities(capabilities) }
    }

    @concurrent private func loadCapabilities(_ capabilities: [Capability]) async throws {
        let names = requiredModels(for: capabilities)
        let nonVision = names.filter { $0 != Self.visionModel }
        try await withThrowingTaskGroup(of: Void.self) { group in
            if !nonVision.isEmpty {
                group.addTask { try await self.load(names: nonVision) }
            }
            if names.contains(Self.visionModel) {
                group.addTask { try await self.loadVision(for: capabilities) }
            }
            try await group.waitForAll()
        }
    }

    public func unload(_ capability: Capability) {
        unload([capability])
    }

    public func unload(_ capabilities: [Capability]) {
        unload(names: requiredModels(for: capabilities))
    }

    public func isLoaded(_ capability: Capability) -> Bool {
        isLoaded([capability])
    }

    public func isLoaded(_ capabilities: [Capability]) -> Bool {
        let loaded = Set(loadedKeys.map(\.name))
        return requiredModels(for: capabilities).allSatisfy { loaded.contains($0) }
    }

    private nonisolated func requiredModels(for capabilities: [Capability]) -> [String] {
        let installed = installedFunctions
        var textModels = Set<String>()
        var mediaModels = Set<String>()
        var cappedImages: [ImageDetail] = []
        for capability in capabilities {
            switch capability {
            case .imagesUpTo(let detail):
                mediaModels.insert(Self.visionModel)
                cappedImages.append(detail)
            case .images:
                mediaModels.insert(Self.visionModel)
                textModels.formUnion(Self.textFunctions(for: .images, among: functions, installed: installed))
            case .audio:
                mediaModels.insert(Self.audioModel)
                textModels.formUnion(Self.textFunctions(for: .audio, among: functions, installed: installed))
            case .queries, .documents, .documentsUpTo:
                textModels.formUnion(Self.textFunctions(for: capability, among: functions, installed: installed))
            }
        }
        let available = installed.union(textModels)
        for detail in cappedImages {
            textModels.formUnion(Self.textFunctions(for: .imagesUpTo(detail), among: functions, installed: available))
        }
        return textModels.union(mediaModels).sorted()
    }

    static func textFunctions(
        for capability: Capability, among functions: [Manifest.Function], installed: Set<String>? = nil
    ) -> [String] {
        func fitting(_ tokens: Int) -> String {
            if let installed,
               let existing = functions.first(where: { installed.contains($0.name) && $0.tokens >= tokens }) {
                return existing.name
            }
            return (functions.first { $0.tokens >= tokens } ?? functions.last!).name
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
                fitting(AudioFeatures.tokens(frames: AudioFeatures.validFrames(samples: seconds * 16_000)) + Self.mediaTokenOverhead)
            }
            return Array(Set(needed)).sorted()
        case .images:
            return Array(Set(ImageDetail.budgets.map { fitting($0 + Self.mediaTokenOverhead) })).sorted()
        case .imagesUpTo(let detail):
            let budget = detail.tokens ?? ImageDetail.budgets.last!
            return [fitting(budget + Self.mediaTokenOverhead)]
        }
    }

    static func loadAudioAssets(in directory: URL) async throws -> AudioAssets {
        guard ModelStore.isInstalled(.audio, in: directory) else { throw GemmbeddingsError.notInstalled("audio") }
        let folder = ModelStore.Component.audio.directory(in: directory)
        try await ModelStore.compileIfNeeded(.audio, directory: folder)
        let manifest = try Manifest(contentsOf: folder.appendingPathComponent(Manifest.fileName))
        guard let frames = manifest.frames else { throw GemmbeddingsError.invalidAsset("audio manifest has no frames") }
        return AudioAssets(
            modelURL: ModelStore.compiledURL(.audio, in: folder), frames: frames,
            filters: try MelFilters(url: folder.appendingPathComponent(ModelStore.melFile)))
    }

    static func visionBudgets(for capabilities: [Capability], among available: [Int]) -> [Int] {
        var maxBudget = 0
        for capability in capabilities {
            switch capability {
            case .images: return available
            case .imagesUpTo(let detail):
                maxBudget = max(maxBudget, detail.tokens ?? (available.last ?? ImageDetail.budgets.last!))
            default: break
            }
        }
        guard maxBudget > 0 else { return available }
        let selected = available.filter { $0 <= maxBudget }
        return selected.isEmpty ? Array(available.prefix(1)) : selected
    }

    static func loadVisionAssets(in directory: URL) async throws -> VisionAssets {
        let folder = ModelStore.Component.vision.directory(in: directory)
        let manifestURL = folder.appendingPathComponent(Manifest.fileName)
        guard FileManager.default.fileExists(atPath: manifestURL.path) else {
            throw GemmbeddingsError.notInstalled("vision")
        }
        try await ModelStore.compileIfNeeded(.vision, directory: folder)
        let manifest = try Manifest(contentsOf: manifestURL)
        guard manifest.format == 2 else { throw GemmbeddingsError.notInstalled("vision") }
        guard let rows = manifest.positionRows else {
            throw GemmbeddingsError.invalidAsset("vision manifest has no positionRows")
        }
        let installedBudgets = ModelStore.installedVisionBudgets(in: directory)
        guard !installedBudgets.isEmpty else { throw GemmbeddingsError.notInstalled("vision") }
        let positions = try PositionTable(url: folder.appendingPathComponent(ModelStore.positionsFile), rows: rows)
        let installedSet = Set(installedBudgets)
        let urls = Dictionary(uniqueKeysWithValues: manifest.functions.filter { installedSet.contains($0.tokens) }.map {
            ($0.tokens, ModelStore.compiledURL(vision: $0.name, in: folder))
        })
        return VisionAssets(budgetURLs: urls, budgets: installedBudgets, positions: positions)
    }
}
