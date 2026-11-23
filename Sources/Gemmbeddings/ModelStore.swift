@preconcurrency import CoreML
import CryptoKit
import Foundation
import Synchronization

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
        guard format == 1, !functions.isEmpty else {
            throw GemmbeddingsError.invalidAsset("unsupported manifest format \(format)")
        }
    }

    var totalSize: Int64 { files.reduce(0) { $0 + $1.size } }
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

    static let tokenizerFile = "tokenizer.bin"
    static let tableFile = "embeddings.q8"
    static let positionsFile = "positions.bf16"
    static let melFile = "mel.f32"

    public typealias Progress = @Sendable (_ file: String, _ completed: Int64, _ total: Int64) -> Void

    public static func isInstalled(_ component: Component = .text, in root: URL) -> Bool {
        let directory = component.directory(in: root)
        guard let manifest = try? Manifest(contentsOf: directory.appendingPathComponent(Manifest.fileName)) else {
            return false
        }
        let manager = FileManager.default
        let sizesMatch = manifest.files.filter { !$0.path.hasPrefix(component.package + ".mlpackage/") }.allSatisfy { file in
            let url = directory.appendingPathComponent(file.path)
            return (try? manager.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.int64Value == file.size
        }
        return sizesMatch && manager.fileExists(atPath: verifiedMarker(in: directory).path)
            && compiledStamp(component, in: directory) == stamp(component, for: manifest)
    }

    public static var backgroundSessionIdentifier: String {
        "\(Bundle.main.bundleIdentifier ?? "Gemmbeddings").gemmbeddings-download"
    }

    @concurrent public static func download(
        _ component: Component = .text, from root: URL, to rootDirectory: URL, session: URLSession? = nil,
        progress: Progress? = nil
    ) async throws {
        let base = component.directory(in: root)
        let directory = component.directory(in: rootDirectory)
        let manager = FileManager.default
        try manager.createDirectory(at: directory, withIntermediateDirectories: true)
        let manifestURL = directory.appendingPathComponent(Manifest.fileName)
        let remote = try await fetch(base.appendingPathComponent(Manifest.fileName), session: session ?? .shared)
        defer { try? manager.removeItem(at: remote) }
        let manifest = try Manifest(contentsOf: remote)
        if let local = try? Manifest(contentsOf: manifestURL), local == manifest, isInstalled(component, in: rootDirectory) { return }
        try? manager.removeItem(at: verifiedMarker(in: directory))

        let written = Tally()
        @Sendable func report(_ path: String, _ bytes: Int64) {
            let completed = written.bytes.withLock { written in
                written[path] = bytes
                return written.values.reduce(0, +)
            }
            progress?(path, completed, manifest.totalSize)
        }
        var missing: [Manifest.File] = []
        for file in manifest.files {
            let destination = directory.appendingPathComponent(file.path)
            if manager.fileExists(atPath: destination.path), try await checksum(of: destination) == file.sha256 {
                report(file.path, file.size)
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
                            try await BackgroundDownloader.shared.file(at: url) { report(file.path, $0) }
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
                    report(file.path, file.size)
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
        for file in manifest.files {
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
        var names = [component.package + ".mlmodelc", Manifest.fileName, verifiedMarker(in: directory).lastPathComponent]
        if let manifest = try? Manifest(contentsOf: directory.appendingPathComponent(Manifest.fileName)) {
            names += Set(manifest.files.map { String($0.path.split(separator: "/").first!) })
        }
        for name in names {
            let url = directory.appendingPathComponent(name)
            if manager.fileExists(atPath: url.path) { try manager.removeItem(at: url) }
        }
    }

    static func compiledURL(_ component: Component, in directory: URL) -> URL {
        directory.appendingPathComponent(component.package + ".mlmodelc")
    }

    static func prepare(_ component: Component, directory: URL) async throws {
        try await Compiler.shared.run(compiledURL(component, in: directory).standardizedFileURL) {
            try await compile(component, directory: directory)
        }
    }

    @concurrent private static func compile(_ component: Component, directory: URL) async throws {
        let manifest = try Manifest(contentsOf: directory.appendingPathComponent(Manifest.fileName))
        let wanted = stamp(component, for: manifest)
        if compiledStamp(component, in: directory) == wanted { return }
        let manager = FileManager.default
        let package = component.package
        let source = directory.appendingPathComponent(package + ".mlpackage")
        guard manager.fileExists(atPath: source.path) else { throw GemmbeddingsError.notInstalled(component.rawValue) }
        let temporary = try await MLModel.compileModel(at: source)
        try wanted.write(to: temporary.appendingPathComponent(stampName), atomically: true, encoding: .utf8)
        let staged = directory.appendingPathComponent("\(package).\(UUID().uuidString).mlmodelc")
        do {
            try manager.moveItem(at: temporary, to: staged)
            let compiled = compiledURL(component, in: directory)
            if manager.fileExists(atPath: compiled.path) { try manager.removeItem(at: compiled) }
            try manager.moveItem(at: staged, to: compiled)
        } catch {
            try? manager.removeItem(at: temporary)
            try? manager.removeItem(at: staged)
            throw error
        }
    }

    private static func finish(_ component: Component, directory: URL) {
        let manager = FileManager.default
        manager.createFile(atPath: verifiedMarker(in: directory).path, contents: Data())
        try? manager.removeItem(at: directory.appendingPathComponent(component.package + ".mlpackage"))
    }

    private static let stampName = "gemmbeddings-manifest"

    private static func stamp(_ component: Component, for manifest: Manifest) -> String {
        manifest.files.filter { $0.path.hasPrefix(component.package + ".mlpackage/") }.map(\.sha256).sorted().joined(separator: ",")
    }

    private static func compiledStamp(_ component: Component, in directory: URL) -> String? {
        try? String(contentsOf: compiledURL(component, in: directory).appendingPathComponent(stampName), encoding: .utf8)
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

private actor Compiler {
    static let shared = Compiler()
    private var running: [URL: Task<Void, any Error>] = [:]

    func run(_ key: URL, _ work: @escaping @Sendable () async throws -> Void) async throws {
        if let task = running[key] { return try await task.value }
        let task = Task { try await work() }
        running[key] = task
        defer { running[key] = nil }
        try await task.value
    }
}

private final class Tally: Sendable {
    let bytes = Mutex([String: Int64]())
}
