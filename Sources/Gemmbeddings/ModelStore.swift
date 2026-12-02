@preconcurrency import CoreML
import CryptoKit
import Foundation

struct Manifest: Codable, Sendable, Equatable {
    struct Function: Codable, Sendable, Equatable {
        let name: String
        let tokens: Int
        let slots: Int
        let patches: Int?

        init(name: String, tokens: Int, slots: Int, patches: Int? = nil) {
            self.name = name
            self.tokens = tokens
            self.slots = slots
            self.patches = patches
        }
    }

    struct File: Codable, Sendable, Equatable {
        let path: String
        let size: Int64
        let sha256: String
    }

    let format: Int
    let functions: [Function]
    let files: [File]
    let positionRows: Int?
    let budgets: [Int]?
    let frames: Int?

    static let fileName = "manifest.json"

    init(contentsOf url: URL) throws {
        do {
            self = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: url))
        } catch {
            throw GemmbeddingsError.invalidAsset("unreadable \(url.lastPathComponent): \(error)")
        }
        guard format == 1 || format == 2, !functions.isEmpty else {
            throw GemmbeddingsError.invalidAsset("unsupported manifest format \(format)")
        }
    }

    var packages: [String] {
        var found: [String] = []
        for file in files {
            let first = String(file.path.prefix { $0 != "/" })
            if first.hasSuffix(".mlpackage"), !found.contains(first) { found.append(first) }
        }
        return found
    }

    var shared: [File] {
        files.filter { !$0.path.contains(".mlpackage/") }
    }

    func files(in package: String) -> [File] {
        files.filter { $0.path.hasPrefix(package + "/") }
    }

    func stamp(of package: String) -> String {
        (files(in: package) + shared.filter { $0.path == ModelStore.weightsFile }).map(\.sha256).sorted().joined(separator: ",")
    }
}

public enum ModelStore {
    public enum Component: String, Sendable, CaseIterable {
        case text
        case vision
        case audio

        var package: String {
            switch self {
            case .text: "GemmbeddingsText"
            case .vision: "GemmbeddingsVision"
            case .audio: "GemmbeddingsAudio"
            }
        }

        func directory(in root: URL) -> URL {
            switch self {
            case .text: root
            case .vision: root.appendingPathComponent("vision", isDirectory: true)
            case .audio: root.appendingPathComponent("audio", isDirectory: true)
            }
        }
    }

    static let tokenizerFile = "tokenizer.flat"
    static let tableFile = "embeddings.q8"
    static let positionsFile = "positions.bf16"
    static let melFile = "mel.f32"
    static let weightsFile = "weight.bin"
    private static let weightsInPackage = "Data/com.apple.CoreML/weights/weight.bin"
    private static let weightsWhenCompiled = "weights/weight.bin"

    public typealias Progress = @Sendable (_ file: String, _ completed: Int64, _ total: Int64) -> Void

    public enum SetupStep: Sendable, Equatable {
        case downloading(Double)
        case preparing
    }

    public static func isInstalled(_ component: Component = .text, in root: URL) -> Bool {
        isInstalled(component, packages: nil, in: root)
    }

    static func isInstalled(_ component: Component, packages wanted: [String]?, in root: URL) -> Bool {
        let directory = component.directory(in: root)
        guard let manifest = try? Manifest(contentsOf: directory.appendingPathComponent(Manifest.fileName)) else {
            return false
        }
        let manager = FileManager.default
        let sizesMatch = manifest.shared.allSatisfy { file in
            let url = directory.appendingPathComponent(file.path)
            return (try? manager.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.int64Value == file.size
        }
        return sizesMatch && manager.fileExists(atPath: verifiedMarker(in: directory).path)
            && (wanted ?? manifest.packages).allSatisfy { compiledStamp($0, in: directory) == manifest.stamp(of: $0) }
    }

    public static func isSetUp(_ capabilities: [Capability], in directory: URL) -> Bool {
        guard let needed = models(for: capabilities, in: directory),
              components(for: capabilities).allSatisfy({ isInstalled($0, packages: packages($0, needed), in: directory) }),
              let prepared = prepared(in: directory)
        else { return false }
        return needed.isSubset(of: prepared)
    }

    private static func packages(_ component: Component, _ models: Set<String>) -> [String]? {
        component == .text ? models.subtracting([Embedder.visionModel, Embedder.audioModel]).sorted().map(package(size:)) : nil
    }

    @concurrent public static func setUp(
        _ capabilities: [Capability], from root: URL, to directory: URL, session: URLSession? = nil,
        progress: (@Sendable (SetupStep) -> Void)? = nil
    ) async throws {
        let models = models(for: capabilities, in: directory)
        let pending = components(for: capabilities).filter { component in
            !(component != .text || models != nil)
                || !isInstalled(component, packages: models.flatMap { packages(component, $0) }, in: directory)
        }
        for (index, component) in pending.enumerated() {
            try await download(component, functions: capabilities, from: root, to: directory, session: session) {
                _, completed, total in
                let part = total > 0 ? Double(completed) / Double(total) : 0
                progress?(.downloading((Double(index) + part) / Double(pending.count)))
            }
        }
        progress?(.preparing)
        let embedder = try await Embedder.load(from: directory)
        let targets = Self.models(for: capabilities, in: directory) ?? []
        var warmed = prepared(in: directory) ?? []
        for name in targets.sorted() where !warmed.contains(name) {
            try await embedder.load([name])
            await embedder.unload([name])
            warmed.insert(name)
            try record(warmed, in: directory)
        }
    }

    private static let system = ProcessInfo.processInfo.operatingSystemVersionString

    private static func preparedRecord(in directory: URL) -> URL {
        directory.appendingPathComponent(".gemmbeddings-prepared")
    }

    private static func prepared(in directory: URL) -> Set<String>? {
        guard let record = try? String(contentsOf: preparedRecord(in: directory), encoding: .utf8) else { return nil }
        let lines = record.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        return lines.first == system ? Set(lines.dropFirst()) : nil
    }

    private static func record(_ models: Set<String>, in directory: URL) throws {
        try ([system] + models.sorted()).joined(separator: "\n")
            .write(to: preparedRecord(in: directory), atomically: true, encoding: .utf8)
    }

    private static func components(for capabilities: [Capability]) -> [Component] {
        Component.allCases.filter { $0 == .text || capabilities.map(\.component).contains($0) }
    }

    private static func models(for capabilities: [Capability], in directory: URL) -> Set<String>? {
        guard let manifest = try? Manifest(contentsOf: directory.appendingPathComponent(Manifest.fileName)) else { return nil }
        return models(for: capabilities, in: manifest)
    }

    static func models(for capabilities: [Capability], in manifest: Manifest) -> Set<String> {
        let functions = manifest.functions.sorted { $0.tokens < $1.tokens }
        var textModels = Set<String>()
        var mediaModels = Set<String>()
        var cappedImages: [ImageDetail] = []
        for capability in capabilities {
            switch capability {
            case .imagesUpTo(let detail):
                mediaModels.insert(Embedder.visionModel)
                cappedImages.append(detail)
            case .images:
                mediaModels.insert(Embedder.visionModel)
                textModels.formUnion(Embedder.textFunctions(for: .images, among: functions))
            case .audio:
                mediaModels.insert(Embedder.audioModel)
                textModels.formUnion(Embedder.textFunctions(for: .audio, among: functions))
            case .queries, .documents, .documentsUpTo:
                textModels.formUnion(Embedder.textFunctions(for: capability, among: functions))
            }
        }
        for detail in cappedImages {
            textModels.formUnion(Embedder.textFunctions(for: .imagesUpTo(detail), among: functions, installed: textModels))
        }
        return textModels.union(mediaModels)
    }

    static func package(size name: String) -> String {
        "\(Component.text.package).\(name).mlpackage"
    }

    private static func model(in package: String, of component: Component) -> String {
        component == .text ? String(package.dropFirst(component.package.count + 1).dropLast(".mlpackage".count)) : component.rawValue
    }

    public static var backgroundSessionIdentifier: String {
        "\(Bundle.main.bundleIdentifier ?? "Gemmbeddings").gemmbeddings-download"
    }

    @concurrent public static func download(
        _ component: Component = .text, from root: URL, to rootDirectory: URL, session: URLSession? = nil,
        progress: Progress? = nil
    ) async throws {
        try await download(component, functions: nil, from: root, to: rootDirectory, session: session) { file, completed, total in
            progress?(file, completed, total)
        }
    }

    @concurrent private static func download(
        _ component: Component, functions capabilities: [Capability]?, from root: URL, to rootDirectory: URL,
        session: URLSession?, progress: (@Sendable (String, Int64, Int64) async -> Void)?
    ) async throws {
        let directory = component.directory(in: rootDirectory)
        try await DirectoryGate.downloads.run(directory.standardizedFileURL) {
            try await performDownload(
                component, functions: capabilities, from: root, to: rootDirectory, session: session, progress: progress
            )
        }
    }

    @concurrent private static func performDownload(
        _ component: Component, functions capabilities: [Capability]?, from root: URL, to rootDirectory: URL,
        session: URLSession?, progress: (@Sendable (String, Int64, Int64) async -> Void)?
    ) async throws {
        let base = component.directory(in: root)
        let directory = component.directory(in: rootDirectory)
        let manager = FileManager.default
        try manager.createDirectory(at: directory, withIntermediateDirectories: true)
        let manifestURL = directory.appendingPathComponent(Manifest.fileName)
        let remote = try await fetch(base.appendingPathComponent(Manifest.fileName), session: session ?? .shared)
        defer { try? manager.removeItem(at: remote) }
        let manifest = try Manifest(contentsOf: remote)
        let wanted =
            if component == .text, let capabilities {
                packages(.text, models(for: capabilities, in: manifest)) ?? manifest.packages
            } else {
                manifest.packages
            }
        let unchanged = (try? Manifest(contentsOf: manifestURL)) == manifest
        if unchanged, isInstalled(component, packages: wanted, in: rootDirectory) { return }
        if !unchanged { try? manager.removeItem(at: verifiedMarker(in: directory)) }

        let needed = manifest.shared + wanted
            .filter { !unchanged || compiledStamp($0, in: directory) != manifest.stamp(of: $0) }
            .flatMap(manifest.files(in:))
        let total = needed.reduce(0) { $0 + $1.size }
        let tracker = FileProgress(total: total, report: progress)
        var missing: [Manifest.File] = []
        for file in needed {
            let destination = directory.appendingPathComponent(file.path)
            if manager.fileExists(atPath: destination.path), try await checksum(of: destination) == file.sha256 {
                await tracker.update(file.path, bytes: file.size)
            } else {
                missing.append(file)
            }
        }
        try await withThrowingTaskGroup(of: Void.self) { group in
            for file in missing {
                group.addTask {
                    let url = base.appendingPathComponent(file.path)
                    let temporary =
                        if let session {
                            try await fetch(url, session: session)
                        } else {
                            try await BackgroundDownloader.shared.file(at: url) { await tracker.update(file.path, bytes: $0) }
                        }
                    defer { try? FileManager.default.removeItem(at: temporary) }
                    let actual = try await checksum(of: temporary)
                    guard actual == file.sha256 else {
                        throw GemmbeddingsError.downloadFailed("\(file.path): checksum \(actual), expected \(file.sha256)")
                    }
                    let destination = directory.appendingPathComponent(file.path)
                    let manager = FileManager.default
                    try manager.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
                    if manager.fileExists(atPath: destination.path) { try manager.removeItem(at: destination) }
                    try manager.moveItem(at: temporary, to: destination)
                    await tracker.update(file.path, bytes: file.size)
                }
            }
            try await group.waitForAll()
        }
        if manager.fileExists(atPath: manifestURL.path) { try manager.removeItem(at: manifestURL) }
        try manager.copyItem(at: remote, to: manifestURL)
        try await prepare(component, directory: directory)
        finish(component, directory: directory)
    }

    public static func handleBackgroundEvents(
        forSession identifier: String, completionHandler: @escaping @Sendable () -> Void
    ) -> Bool {
        return BackgroundDownloader.shared.handleEvents(forSession: identifier, completionHandler: completionHandler)
    }

    @concurrent public static func install(_ component: Component = .text, from root: URL) async throws {
        if isInstalled(component, in: root) { return }
        let directory = component.directory(in: root)
        let manifest = try Manifest(contentsOf: directory.appendingPathComponent(Manifest.fileName))
        let waiting = manifest.packages.filter { compiledStamp($0, in: directory) != manifest.stamp(of: $0) }
        for file in manifest.shared + waiting.flatMap(manifest.files(in:)) {
            let actual = try await checksum(of: directory.appendingPathComponent(file.path))
            guard actual == file.sha256 else {
                throw GemmbeddingsError.invalidAsset("\(file.path): checksum \(actual), expected \(file.sha256)")
            }
        }
        try await prepare(component, directory: directory)
        finish(component, directory: directory)
    }

    @concurrent public static func remove(_ component: Component = .text, from root: URL) async throws {
        let manager = FileManager.default
        let directory = component.directory(in: root)
        var names = [Manifest.fileName, verifiedMarker(in: directory).lastPathComponent]
        names += ((try? manager.contentsOfDirectory(atPath: directory.path)) ?? []).filter {
            $0.hasPrefix(component.package) && ($0.hasSuffix(".mlmodelc") || $0.hasSuffix(".mlpackage"))
        }
        if let manifest = try? Manifest(contentsOf: directory.appendingPathComponent(Manifest.fileName)) {
            names += manifest.shared.map { String($0.path.prefix { $0 != "/" }) }
            if let prepared = prepared(in: root) {
                try record(prepared.subtracting(manifest.packages.map { model(in: $0, of: component) }), in: root)
            }
        }
        for name in Set(names) {
            let url = directory.appendingPathComponent(name)
            if manager.fileExists(atPath: url.path) { try manager.removeItem(at: url) }
        }
    }

    static func compiledURL(_ component: Component, in directory: URL) -> URL {
        compiledURL(component.package + ".mlpackage", in: directory)
    }

    static func compiledURL(size name: String, in directory: URL) -> URL {
        compiledURL(package(size: name), in: directory)
    }

    private static func compiledURL(_ package: String, in directory: URL) -> URL {
        directory.appendingPathComponent(String(package.dropLast(".mlpackage".count)) + ".mlmodelc")
    }

    static func prepare(_ component: Component, directory: URL) async throws {
        try await DirectoryGate.compiles.run(directory.standardizedFileURL) {
            try await compile(component, directory: directory)
        }
    }

    @concurrent private static func compile(_ component: Component, directory: URL) async throws {
        let manifest = try Manifest(contentsOf: directory.appendingPathComponent(Manifest.fileName))
        let manager = FileManager.default
        let weights = directory.appendingPathComponent(weightsFile)
        let sharesWeights = manifest.shared.contains { $0.path == weightsFile }
        for package in manifest.packages {
            let wanted = manifest.stamp(of: package)
            let source = directory.appendingPathComponent(package)
            guard compiledStamp(package, in: directory) != wanted, manager.fileExists(atPath: source.path) else { continue }
            if sharesWeights {
                let inside = source.appendingPathComponent(weightsInPackage)
                try manager.createDirectory(at: inside.deletingLastPathComponent(), withIntermediateDirectories: true)
                if manager.fileExists(atPath: inside.path) { try manager.removeItem(at: inside) }
                try manager.linkItem(at: weights, to: inside)
            }
            let temporary = try await MLModel.compileModel(at: source)
            let staged = directory.appendingPathComponent("\(UUID().uuidString).mlmodelc")
            do {
                try manager.moveItem(at: temporary, to: staged)
                if sharesWeights {
                    let copy = staged.appendingPathComponent(weightsWhenCompiled)
                    try manager.removeItem(at: copy)
                    try manager.linkItem(at: weights, to: copy)
                }
                try wanted.write(to: staged.appendingPathComponent(stampName), atomically: true, encoding: .utf8)
                let compiled = compiledURL(package, in: directory)
                if manager.fileExists(atPath: compiled.path) { try manager.removeItem(at: compiled) }
                try manager.moveItem(at: staged, to: compiled)
            } catch {
                try? manager.removeItem(at: temporary)
                try? manager.removeItem(at: staged)
                throw error
            }
            let root = component == .text ? directory : directory.deletingLastPathComponent()
            if let prepared = prepared(in: root) {
                try record(prepared.subtracting([model(in: package, of: component)]), in: root)
            }
        }
    }

    private static func finish(_ component: Component, directory: URL) {
        let manager = FileManager.default
        manager.createFile(atPath: verifiedMarker(in: directory).path, contents: Data())
        for name in (try? manager.contentsOfDirectory(atPath: directory.path)) ?? []
        where name.hasPrefix(component.package) && name.hasSuffix(".mlpackage") {
            try? manager.removeItem(at: directory.appendingPathComponent(name))
        }
    }

    private static let stampName = "gemmbeddings-manifest"

    private static func compiledStamp(_ package: String, in directory: URL) -> String? {
        try? String(contentsOf: compiledURL(package, in: directory).appendingPathComponent(stampName), encoding: .utf8)
    }

    private static func verifiedMarker(in directory: URL) -> URL {
        directory.appendingPathComponent(".gemmbeddings-verified")
    }

    private static func fetch(_ url: URL, session: URLSession) async throws -> URL {
        var request = URLRequest(url: url)
        request.cachePolicy = .reloadIgnoringLocalCacheData
        let (temporary, response) = try await session.download(for: request)
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            try? FileManager.default.removeItem(at: temporary)
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            throw GemmbeddingsError.downloadFailed("\(url.lastPathComponent): HTTP \(status)")
        }
        return temporary
    }

    static func checksum(of file: URL) async throws -> String {
        let handle = try FileHandle(forReadingFrom: file)
        defer { try? handle.close() }
        var digest = SHA256()
        while let chunk = try handle.read(upToCount: 4 << 20), !chunk.isEmpty {
            digest.update(data: chunk)
            try Task.checkCancellation()
            await Task.yield()
        }
        return digest.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

private actor DirectoryGate {
    static let downloads = DirectoryGate()
    static let compiles = DirectoryGate()
    private var running: [URL: Task<Void, any Error>] = [:]

    func run(_ key: URL, _ work: @escaping @Sendable () async throws -> Void) async throws {
        while let task = running[key] {
            _ = try? await task.value
        }
        let task = Task { try await work() }
        running[key] = task
        defer { running[key] = nil }
        try await task.value
    }
}

private actor FileProgress {
    private var written: [String: Int64] = [:]
    private let total: Int64
    private let report: (@Sendable (String, Int64, Int64) async -> Void)?

    init(total: Int64, report: (@Sendable (String, Int64, Int64) async -> Void)?) {
        self.total = total
        self.report = report
    }

    func update(_ path: String, bytes: Int64) async {
        written[path] = bytes
        await report?(path, written.values.reduce(0, +), total)
    }
}
